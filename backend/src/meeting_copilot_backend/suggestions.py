"""Provider-neutral, session-local suggestion generation foundation."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field, TypeAdapter

from meeting_copilot_backend.skills import ActiveSkill
from meeting_copilot_backend.suggestion_deduplication import postprocess_suggestions

logger = logging.getLogger("meeting_copilot_backend.suggestions")

SuggestionLanguage = Literal["en", "ru"]

SuggestionKind = Literal[
    "fact",
    "previous_decision",
    "contradiction",
    "question",
    "technical_risk",
    "missing_information",
    "action",
    "suggested_response",
]


class MeetingUtterance(BaseModel):
    source: Literal["system", "microphone"]
    text: str


class Suggestion(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    kind: SuggestionKind
    text: str
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class SuggestionRequest(BaseModel):
    utterances: list[MeetingUtterance]
    context_results: list[dict[str, object]]
    generation_id: str | None = None
    language: SuggestionLanguage = "en"
    meeting_instructions: str | None = None
    recent_suggestions: list[Suggestion] = Field(default_factory=list)
    active_skills: tuple[ActiveSkill, ...] = ()


class SuggestionResponse(BaseModel):
    suggestions: list[Suggestion] = Field(default_factory=list)


class SuggestionEvidence(BaseModel):
    """Display-safe provenance attached only to meeting transport events."""

    chunk_id: str
    filename: str
    section: str | None = None
    page_number: int | None = None


class SuggestionGenerator(Protocol):
    async def generate(self, request: SuggestionRequest) -> SuggestionResponse: ...


class FakeSuggestionGenerator:
    async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
        logger.info(
            "FakeSuggestionGenerator entered utterances=%s context=%s",
            len(request.utterances),
            len(request.context_results),
        )
        if not request.utterances:
            return SuggestionResponse()
        evidence = [str(item["chunk_id"]) for item in request.context_results if "chunk_id" in item]
        return SuggestionResponse(
            suggestions=[
                Suggestion(
                    kind="fact", text="Suggestion pipeline is active.", evidence_chunk_ids=evidence
                )
            ]
        )


@dataclass(frozen=True)
class SuggestionConfig:
    window_size: int = 6
    recent_suggestions_size: int = 6
    debounce_seconds: float = 2.0


class SuggestionCoordinator:
    def __init__(
        self,
        generator: SuggestionGenerator,
        emit: Callable[[dict[str, object]], Awaitable[None]],
        config: SuggestionConfig = SuggestionConfig(),
        active_skills: tuple[ActiveSkill, ...] = (),
        language: SuggestionLanguage = "en",
        session_id: str | None = None,
    ) -> None:
        self._generator = generator
        self._emit = emit
        self._config = config
        self._active_skills = active_skills
        self._language = TypeAdapter(SuggestionLanguage).validate_python(language)
        self._session_id = session_id
        self._utterances: deque[MeetingUtterance] = deque(maxlen=config.window_size)
        self._recent_suggestions: deque[Suggestion] = deque(maxlen=config.recent_suggestions_size)
        self._generation = 0
        self._task: asyncio.Task[None] | None = None

    def add_utterance(self, source: str, text: str) -> None:
        self._utterances.append(MeetingUtterance(source=source, text=text))
        logger.info("Suggestion history updated source=%s count=%s", source, len(self._utterances))

    def context_updated(self, results: list[dict[str, object]]) -> None:
        self._generation += 1
        if self._task:
            self._task.cancel()
        generation = self._generation
        logger.info(
            "Suggestion lifecycle session=%s generation_id=suggestion-%s state=scheduled",
            self._session_id,
            generation,
        )
        self._task = asyncio.create_task(self._generate(generation, results))

    async def close(self) -> None:
        self._generation += 1
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _generate(self, generation: int, results: list[dict[str, object]]) -> None:
        generation_id = f"suggestion-{generation}"
        try:
            await asyncio.sleep(self._config.debounce_seconds)
            logger.info(
                "Suggestion generation start generation=%s utterances=%s context=%s language=%s",
                generation,
                len(self._utterances),
                len(results),
                self._language,
            )
            request = SuggestionRequest(
                utterances=list(self._utterances),
                context_results=results,
                generation_id=generation_id,
                recent_suggestions=list(self._recent_suggestions),
                active_skills=self._active_skills,
                language=self._language,
            )
            logger.info("SuggestionRequest constructed generation=%s", generation)
            if generation != self._generation:
                self._log_lifecycle(generation_id, "superseded")
                return

            self._log_lifecycle(generation_id, "pending")
            await self._emit({"type": "suggestion.started", "generation_id": generation_id})
            if generation != self._generation:
                self._log_lifecycle(generation_id, "superseded")
                return

            evidence_context = [item.copy() for item in request.context_results]
            response = await self._generator.generate(request)
            suggestions = postprocess_suggestions(request, response.suggestions)
            if generation == self._generation:
                logger.info("Suggestion generator returned count=%s", len(suggestions))
                logger.info("suggestion.updated created count=%s", len(suggestions))
                await self._emit(
                    {
                        "type": "suggestion.updated",
                        "generation_id": generation_id,
                        "suggestions": suggestion_transport_payloads(suggestions, evidence_context),
                    }
                )
                if generation == self._generation:
                    self._log_lifecycle(generation_id, "completed")
                    self._recent_suggestions.extend(suggestions)
                else:
                    self._log_lifecycle(generation_id, "superseded")
            else:
                self._log_lifecycle(generation_id, "superseded")
        except asyncio.CancelledError:
            self._log_lifecycle(generation_id, "superseded")
            raise
        except Exception:
            if generation == self._generation:
                logger.exception(
                    "Suggestion generation failed stage=generate generation=%s", generation
                )
                self._log_lifecycle(generation_id, "failed")
                await self._emit(
                    {
                        "type": "suggestion.error",
                        "generation_id": generation_id,
                        "message": "Suggestions are unavailable.",
                    }
                )
            else:
                self._log_lifecycle(generation_id, "superseded")

    def _log_lifecycle(self, generation_id: str, state: str) -> None:
        logger.info(
            "Suggestion lifecycle session=%s generation_id=%s state=%s",
            self._session_id,
            generation_id,
            state,
        )


def suggestion_transport_payloads(
    suggestions: list[Suggestion],
    context_results: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Attach existing retrieval provenance without another database lookup."""
    evidence_by_chunk_id: dict[str, SuggestionEvidence] = {}
    for result in context_results:
        chunk_id = result.get("chunk_id")
        filename = result.get("filename")
        if not isinstance(chunk_id, str) or not isinstance(filename, str):
            continue
        section = result.get("section")
        page_number = result.get("page_number")
        if chunk_id in evidence_by_chunk_id:
            continue
        evidence_by_chunk_id[chunk_id] = SuggestionEvidence(
            chunk_id=chunk_id,
            filename=filename,
            section=section if isinstance(section, str) else None,
            page_number=page_number if isinstance(page_number, int) else None,
        )

    payloads: list[dict[str, object]] = []
    for suggestion in suggestions:
        payload = suggestion.model_dump(mode="json")
        chunk_ids = list(
            dict.fromkeys(
                chunk_id
                for chunk_id in suggestion.evidence_chunk_ids
                if chunk_id in evidence_by_chunk_id
            )
        )
        payload["evidence_chunk_ids"] = chunk_ids
        evidence = [
            evidence_by_chunk_id[chunk_id].model_dump(mode="json") for chunk_id in chunk_ids
        ]
        if evidence:
            payload["evidence"] = evidence
        payloads.append(payload)
    return payloads
