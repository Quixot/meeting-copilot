"""Active WebSocket delivery for shared in-memory meeting sessions."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Awaitable, Callable
from uuid import UUID

from pydantic import TypeAdapter

from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.meeting_artifact_provider import create_meeting_artifact_provider
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactConfig,
    ArtifactUtterance,
    MeetingArtifactCoordinator,
    MeetingArtifactProvider,
    prepare_transcript,
)
from meeting_copilot_backend.meeting_history import MeetingHistoryRepository
from meeting_copilot_backend.relevance import RelevanceService
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.skills import MAX_ACTIVE_SKILLS, ActiveSkill
from meeting_copilot_backend.suggestion_provider import create_suggestion_generator
from meeting_copilot_backend.suggestions import SuggestionCoordinator, SuggestionLanguage
from meeting_copilot_backend.transcript_repair import TranscriptRepairProvider

logger = logging.getLogger("meeting_copilot_backend.context")
Emitter = Callable[[dict[str, object]], Awaitable[None]]


@dataclass
class MeetingSessionState:
    retriever: MeetingContextRetriever
    suggestions: SuggestionCoordinator
    artifacts: MeetingArtifactCoordinator
    connections: dict[int, tuple[str, Emitter]] = field(default_factory=dict)
    accepted_utterances: list[ArtifactUtterance] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    active_skills: tuple[ActiveSkill, ...] = ()
    active_skill_ids: tuple[str, ...] = ()
    language: SuggestionLanguage = "en"


class MeetingSessionRegistry:
    def __init__(
        self,
        retrieval: RetrievalService,
        language: str | None = "en",
        relevance: RelevanceService | None = None,
        repair: TranscriptRepairProvider | None = None,
        repair_timeout_seconds: float = 20.0,
        context_config: ContextRetrievalConfig = ContextRetrievalConfig(),
        artifact_provider: MeetingArtifactProvider | None = None,
        artifact_config: ArtifactConfig | None = None,
        history: MeetingHistoryRepository | None = None,
        trace_event: Callable[..., None] | None = None,
    ) -> None:
        self._retrieval = retrieval
        self._relevance = relevance
        self._repair = repair
        self._repair_timeout_seconds = repair_timeout_seconds
        self._context_config = context_config
        self._artifact_provider = artifact_provider or create_meeting_artifact_provider()
        self._artifact_config = artifact_config or ArtifactConfig.from_environment()
        self._history = history
        self._trace_event = trace_event
        self._language = TypeAdapter(SuggestionLanguage).validate_python(language)
        self._sessions: dict[str, MeetingSessionState] = {}
        self._activation_lock = asyncio.Lock()

    def activate(
        self, session_id: str, source: str, connection: object, emit: Emitter
    ) -> MeetingContextRetriever:
        state = self._sessions.get(session_id)
        if state is None:
            state = self._create_state(session_id, (), ())
        state.connections[id(connection)] = (source, emit)
        logger.debug("Attached %s to %s (%s active)", source, session_id, len(state.connections))
        return state.retriever

    async def activate_with_skills(
        self,
        session_id: str,
        source: str,
        connection: object,
        emit: Emitter,
        active_skill_ids: list[str],
        resolve_skills: Callable[[list[str]], Awaitable[tuple[ActiveSkill, ...]]],
    ) -> MeetingContextRetriever:
        if len(active_skill_ids) > MAX_ACTIVE_SKILLS:
            raise ValueError("At most 3 active Skills are allowed.")
        try:
            normalized = tuple(str(UUID(item)) for item in active_skill_ids)
        except ValueError as error:
            raise ValueError("Active Skill IDs must be valid UUIDs.") from error
        if len(set(normalized)) != len(normalized):
            raise ValueError("Active Skill IDs must not contain duplicates.")
        async with self._activation_lock:
            state = self._sessions.get(session_id)
            if state is None:
                snapshots = await resolve_skills(list(normalized))
                state = self._create_state(session_id, normalized, snapshots)
            elif state.active_skill_ids != normalized:
                raise ValueError("This meeting already started with a different Skill selection.")
            state.connections[id(connection)] = (source, emit)
            return state.retriever

    def _create_state(
        self,
        session_id: str,
        active_skill_ids: tuple[str, ...],
        active_skills: tuple[ActiveSkill, ...],
    ) -> MeetingSessionState:
        state = MeetingSessionState(
            MeetingContextRetriever(
                self._retrieval,
                lambda event: self._emit(session_id, event),
                config=self._context_config,
                relevance=self._relevance,
                repair=self._repair,
                repair_timeout_seconds=self._repair_timeout_seconds,
                session_id=session_id,
            ),
            SuggestionCoordinator(
                create_suggestion_generator(),
                lambda event: self._emit(session_id, event),
                active_skills=active_skills,
                language=self._language,
                session_id=session_id,
            ),
            MeetingArtifactCoordinator(self._artifact_provider, self._artifact_config),
            active_skills=active_skills,
            active_skill_ids=active_skill_ids,
            language=self._language,
        )
        self._sessions[session_id] = state
        logger.debug(
            "Created meeting session %s with %s active Skills", session_id, len(active_skills)
        )
        return state

    async def deactivate(
        self,
        session_id: str | None,
        source: str | None,
        connection: object | None,
        *,
        finalize: bool = False,
    ) -> bool:
        if (
            not session_id
            or connection is None
            or (state := self._sessions.get(session_id)) is None
        ):
            return False
        detached = state.connections.pop(id(connection), None)
        if detached is None:
            return False
        logger.debug("Detached %s from %s (%s active)", source, session_id, len(state.connections))
        if not state.connections:
            self._sessions.pop(session_id, None)
            await state.retriever.close()
            await state.suggestions.close()
            if finalize:
                if self._history is None:
                    await state.artifacts.complete(
                        session_id, state.accepted_utterances, detached[1]
                    )
                else:
                    prepared = prepare_transcript(state.accepted_utterances, self._artifact_config)
                    persisted = await self._history.finalize(
                        session_id,
                        state.started_at,
                        datetime.now(timezone.utc),
                        state.accepted_utterances,
                        generate_artifact=prepared is not None,
                    )
                    if persisted.created and prepared is not None:
                        await state.artifacts.complete(
                            session_id,
                            state.accepted_utterances,
                            detached[1],
                            on_ready=lambda artifact: self._history.store_artifact(
                                persisted.id, session_id, artifact
                            ),
                            on_failed=lambda: self._history.mark_artifact_failed(
                                persisted.id, session_id
                            ),
                        )
            logger.debug("Removed meeting session %s", session_id)
            return finalize
        return False

    def add_utterance(self, session_id: str | None, source: str, text: str) -> None:
        if session_id and (state := self._sessions.get(session_id)) is not None:
            state.suggestions.add_utterance(source, text)
            state.accepted_utterances.append(ArtifactUtterance(source=source, text=text))

    async def _emit(self, session_id: str, event: dict[str, object]) -> None:
        if (
            event.get("type") == "context.updated"
            and (state := self._sessions.get(session_id)) is not None
        ):
            results = event.get("results")
            if isinstance(results, list):
                if self._trace_event is not None:
                    self._trace_event(session_id, "suggestion.trigger", context_count=len(results))
                logger.info(
                    "context.updated handed to SuggestionCoordinator session=%s results=%s",
                    session_id,
                    len(results),
                )
                state.suggestions.context_updated(results)
        if self._trace_event is not None and event.get("type") in {
            "context.updated",
            "context.error",
            "suggestion.started",
            "suggestion.updated",
            "suggestion.error",
        }:
            event_type = str(event["type"])
            details: dict[str, object] = {}
            if event_type == "context.updated":
                details["result_count"] = len(event.get("results", []))
            elif event_type.startswith("suggestion."):
                details["generation_id"] = event.get("generation_id")
                if event_type == "suggestion.updated":
                    details["suggestion_count"] = len(event.get("suggestions", []))
            self._trace_event(session_id, event_type, **details)
        state = self._sessions.get(session_id)
        while state and state.connections:
            token = min(state.connections)
            source, emit = state.connections[token]
            try:
                await emit(event)
                logger.debug("Delivered %s to %s in %s", event["type"], source, session_id)
                if event["type"] == "suggestion.updated":
                    logger.info(
                        "suggestion.updated delivery success session=%s source=%s",
                        session_id,
                        source,
                    )
                return
            except RuntimeError:
                state.connections.pop(token, None)
                logger.debug("Dropped stale %s connection in %s", source, session_id)
        logger.debug("Dropped %s; no active connection for %s", event["type"], session_id)
