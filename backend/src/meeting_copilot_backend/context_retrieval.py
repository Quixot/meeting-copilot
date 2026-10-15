"""Session-local, debounced retrieval for completed meeting transcripts."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable

from meeting_copilot_backend.relevance import RelevanceService
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.transcript_quality import is_standalone_acknowledgement
from meeting_copilot_backend.transcription import TranscriptResult

logger = logging.getLogger("meeting_copilot_backend.context")


@dataclass(frozen=True)
class ContextRetrievalConfig:
    window_size: int = 3
    debounce_seconds: float = 1.5
    result_limit: int = 3
    minimum_words: int = 4


class MeetingContextRetriever:
    def __init__(
        self,
        retrieval: RetrievalService,
        emit: Callable[[dict[str, object]], Awaitable[None]],
        config: ContextRetrievalConfig = ContextRetrievalConfig(),
        search: Callable[[str, int], Awaitable[list[object]]] | None = None,
        relevance: RelevanceService | None = None,
    ) -> None:
        self._retrieval = retrieval
        self._emit = emit
        self._config = config
        self._entries: deque[TranscriptResult] = deque(maxlen=config.window_size)
        self._generation = 0
        self._task: asyncio.Task[None] | None = None
        self._search = search or self._database_search
        self._relevance = relevance

    def add(self, transcript: TranscriptResult) -> None:
        self._entries.append(transcript)
        logger.debug(
            "Context accepted source=%s excerpt=%r window=%s",
            transcript.source,
            transcript.text[:80],
            len(self._entries),
        )
        self._generation += 1
        if self._task:
            self._task.cancel()
        generation = self._generation
        logger.debug("Context debounce scheduled generation=%s", generation)
        self._task = asyncio.create_task(self._retrieve(generation))

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _retrieve(self, generation: int) -> None:
        try:
            await asyncio.sleep(self._config.debounce_seconds)
            query = " ".join(entry.text.strip() for entry in self._entries).strip()
            if len(query.split()) < self._config.minimum_words or is_standalone_acknowledgement(
                query
            ):
                logger.debug("Context rejected generation=%s", generation)
                return
            logger.debug(
                "Context retrieval start generation=%s excerpt=%r", generation, query[:120]
            )
            candidate_limit = (
                self._relevance.config.candidate_k
                if self._relevance is not None and self._relevance.config.enabled
                else self._config.result_limit
            )
            results = await self._search(query, candidate_limit)
            if self._relevance is not None:
                results = await self._relevance.filter(query, results)
            logger.debug(
                "Context retrieval results generation=%s count=%s", generation, len(results)
            )
            if generation != self._generation:
                return
            logger.debug("Context updated emit generation=%s", generation)
            await self._emit(
                {
                    "type": "context.updated",
                    "query": query,
                    "results": [item.model_dump(mode="json") for item in results],
                }
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Context retrieval failed generation=%s", generation)
            if generation == self._generation:
                await self._emit(
                    {"type": "context.error", "message": "Relevant context is unavailable."}
                )

    async def _database_search(self, query: str, limit: int) -> list[object]:
        logger.debug("Context database search entered excerpt=%r", query[:120])
        from meeting_copilot_backend.knowledge_database import sessions

        async with sessions() as session:
            return list(await self._retrieval.search(query, limit, session))
