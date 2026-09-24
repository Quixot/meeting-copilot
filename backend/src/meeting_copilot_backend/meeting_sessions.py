"""Active WebSocket delivery for shared in-memory meeting sessions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from meeting_copilot_backend.context_retrieval import MeetingContextRetriever
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.suggestion_provider import create_suggestion_generator
from meeting_copilot_backend.suggestions import SuggestionCoordinator

logger = logging.getLogger("meeting_copilot_backend.context")
Emitter = Callable[[dict[str, object]], Awaitable[None]]


@dataclass
class MeetingSessionState:
    retriever: MeetingContextRetriever
    suggestions: SuggestionCoordinator
    connections: dict[int, tuple[str, Emitter]] = field(default_factory=dict)


class MeetingSessionRegistry:
    def __init__(self, retrieval: RetrievalService) -> None:
        self._retrieval = retrieval
        self._sessions: dict[str, MeetingSessionState] = {}

    def activate(
        self, session_id: str, source: str, connection: object, emit: Emitter
    ) -> MeetingContextRetriever:
        state = self._sessions.get(session_id)
        if state is None:
            state = MeetingSessionState(
                MeetingContextRetriever(
                    self._retrieval, lambda event: self._emit(session_id, event)
                ),
                SuggestionCoordinator(
                    create_suggestion_generator(), lambda event: self._emit(session_id, event)
                ),
            )
            self._sessions[session_id] = state
            logger.debug("Created meeting session %s", session_id)
        state.connections[id(connection)] = (source, emit)
        logger.debug("Attached %s to %s (%s active)", source, session_id, len(state.connections))
        return state.retriever

    async def deactivate(
        self, session_id: str | None, source: str | None, connection: object | None
    ) -> None:
        if (
            not session_id
            or connection is None
            or (state := self._sessions.get(session_id)) is None
        ):
            return
        state.connections.pop(id(connection), None)
        logger.debug("Detached %s from %s (%s active)", source, session_id, len(state.connections))
        if not state.connections:
            self._sessions.pop(session_id, None)
            await state.retriever.close()
            await state.suggestions.close()
            logger.debug("Removed meeting session %s", session_id)

    def add_utterance(self, session_id: str | None, source: str, text: str) -> None:
        if session_id and (state := self._sessions.get(session_id)) is not None:
            state.suggestions.add_utterance(source, text)

    async def _emit(self, session_id: str, event: dict[str, object]) -> None:
        if (
            event.get("type") == "context.updated"
            and (state := self._sessions.get(session_id)) is not None
        ):
            results = event.get("results")
            if isinstance(results, list):
                logger.info(
                    "context.updated handed to SuggestionCoordinator session=%s results=%s",
                    session_id,
                    len(results),
                )
                state.suggestions.context_updated(results)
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
