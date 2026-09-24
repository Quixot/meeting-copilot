"""Provider-neutral, session-local suggestion generation foundation."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from meeting_copilot_backend.suggestion_deduplication import postprocess_suggestions

logger = logging.getLogger("meeting_copilot_backend.suggestions")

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
    meeting_instructions: str | None = None
    recent_suggestions: list[Suggestion] = Field(default_factory=list)


class SuggestionResponse(BaseModel):
    suggestions: list[Suggestion] = Field(default_factory=list)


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
    ) -> None:
        self._generator = generator
        self._emit = emit
        self._config = config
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
        logger.info("Suggestion debounce scheduled generation=%s", generation)
        self._task = asyncio.create_task(self._generate(generation, results))

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _generate(self, generation: int, results: list[dict[str, object]]) -> None:
        try:
            await asyncio.sleep(self._config.debounce_seconds)
            logger.info(
                "Suggestion generation start generation=%s utterances=%s context=%s",
                generation,
                len(self._utterances),
                len(results),
            )
            request = SuggestionRequest(
                utterances=list(self._utterances),
                context_results=results,
                recent_suggestions=list(self._recent_suggestions),
            )
            logger.info("SuggestionRequest constructed generation=%s", generation)
            response = await self._generator.generate(request)
            suggestions = postprocess_suggestions(request, response.suggestions)
            if generation == self._generation:
                logger.info("Suggestion generator returned count=%s", len(suggestions))
                logger.info("suggestion.updated created count=%s", len(suggestions))
                await self._emit(
                    {
                        "type": "suggestion.updated",
                        "suggestions": [item.model_dump(mode="json") for item in suggestions],
                    }
                )
                self._recent_suggestions.extend(suggestions)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Suggestion generation failed stage=generate generation=%s", generation
            )
            if generation == self._generation:
                await self._emit(
                    {"type": "suggestion.error", "message": "Suggestions are unavailable."}
                )
