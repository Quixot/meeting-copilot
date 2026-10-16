"""Session-local, debounced retrieval for completed meeting transcripts."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Awaitable, Callable, Literal

from pydantic import BaseModel

from meeting_copilot_backend.relevance import RelevanceService
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.retrieval_query_policy import (
    RetrievalQueryDecision,
    RetrievalQueryStrategy,
    build_retrieval_query,
)
from meeting_copilot_backend.transcript_quality import is_standalone_acknowledgement
from meeting_copilot_backend.transcript_repair import (
    RepairChange,
    RepairRequest,
    TranscriptRepairProvider,
    evaluate_repair_policy,
    validate_source,
)
from meeting_copilot_backend.transcription import TranscriptResult

logger = logging.getLogger("meeting_copilot_backend.context")


class AppliedRepairProvenance(BaseModel):
    """Effective retrieval-only repair for one completed second pass."""

    applied: Literal[True] = True
    raw_text: str
    repaired_text: str
    changes: list[RepairChange]
    proposal_status: Literal["accepted"] = "accepted"
    query_source: Literal["repaired_second_pass"] = "repaired_second_pass"


@dataclass(frozen=True)
class ContextRetrievalConfig:
    window_size: int = 3
    debounce_seconds: float = 1.5
    result_limit: int = 3
    minimum_words: int = 4
    query_strategy: RetrievalQueryStrategy = RetrievalQueryStrategy.REFERENTIAL_PREVIOUS

    def __post_init__(self) -> None:
        try:
            strategy = RetrievalQueryStrategy(self.query_strategy)
        except ValueError as error:
            raise ValueError(
                "RETRIEVAL_QUERY_STRATEGY must be 'referential_previous' or 'current_rolling'"
            ) from error
        object.__setattr__(self, "query_strategy", strategy)

    @classmethod
    def from_environment(cls) -> ContextRetrievalConfig:
        return cls(query_strategy=os.getenv("RETRIEVAL_QUERY_STRATEGY", "referential_previous"))


class MeetingContextRetriever:
    def __init__(
        self,
        retrieval: RetrievalService,
        emit: Callable[[dict[str, object]], Awaitable[None]],
        config: ContextRetrievalConfig = ContextRetrievalConfig(),
        search: Callable[[str, int], Awaitable[list[object]]] | None = None,
        relevance: RelevanceService | None = None,
        repair: TranscriptRepairProvider | None = None,
        repair_timeout_seconds: float = 20.0,
        session_id: str | None = None,
    ) -> None:
        if repair_timeout_seconds <= 0:
            raise ValueError("repair_timeout_seconds must be positive")
        self._retrieval = retrieval
        self._emit = emit
        self._config = config
        self._entries: deque[TranscriptResult] = deque(maxlen=config.window_size)
        self._generation = 0
        self._task: asyncio.Task[None] | None = None
        self._search = search or self._database_search
        self._relevance = relevance
        self._repair = repair
        self._repair_timeout_seconds = repair_timeout_seconds
        self._session_id = session_id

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
        self._generation += 1
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _retrieve(self, generation: int) -> None:
        try:
            await asyncio.sleep(self._config.debounce_seconds)
            entries = tuple(self._entries)
            current = entries[-1]
            history = tuple(entry.text for entry in entries[:-1])
            first_query = build_retrieval_query(
                history, current.text, current.language, self._config.query_strategy
            )
            query = first_query.query
            if len(query.split()) < self._config.minimum_words or is_standalone_acknowledgement(
                query
            ):
                logger.debug("Context rejected generation=%s", generation)
                return
            self._log_query(first_query, "raw_first_pass", generation)
            logger.debug(
                "Context retrieval start generation=%s excerpt=%r", generation, query[:120]
            )
            candidate_limit = (
                self._relevance.config.candidate_k
                if self._relevance is not None and self._relevance.config.enabled
                else self._config.result_limit
            )
            results, first_completed, first_e5_ms, first_bge_ms = await self._search_and_filter(
                query, candidate_limit
            )
            if generation != self._generation:
                return
            first_count = len(results)
            fallback_triggered = (
                first_count == 0
                and first_completed
                and self._repair is not None
                and self._relevance is not None
                and self._relevance.config.enabled
            )
            provider_invoked = False
            proposal_status = "not_attempted"
            repair_changed = False
            repair_ms: float | None = None
            second_executed = False
            second_completed: bool | None = None
            second_count: int | None = None
            second_e5_ms: float | None = None
            second_bge_ms: float | None = None
            context_source = "first_pass" if results else "none"
            repair_provenance: AppliedRepairProvenance | None = None

            if fallback_triggered:
                provider_invoked = True
                started = perf_counter()
                try:
                    repair_input = (
                        query
                        if self._config.query_strategy is RetrievalQueryStrategy.CURRENT_ROLLING
                        else current.text
                    )
                    request = RepairRequest(raw_text=repair_input, language=current.language)
                    assert self._repair is not None
                    repair = await asyncio.wait_for(
                        self._repair.repair(request), timeout=self._repair_timeout_seconds
                    )
                    repair_ms = (perf_counter() - started) * 1000
                    if generation != self._generation:
                        return
                    validate_source(request, repair)
                    proposal_status = repair.proposal_status or "unchanged"
                    repair_changed = repair.changed
                    if repair.changed:
                        decision = evaluate_repair_policy(request, repair.repaired_text)
                        if not decision.accepted:
                            proposal_status = "policy_rejected"
                            repair_changed = False
                            logger.warning(
                                "Context repair rejected generation=%s reason=%s",
                                generation,
                                decision.reason,
                            )
                        else:
                            second_executed = True
                            try:
                                second_query = (
                                    RetrievalQueryDecision(
                                        repair.repaired_text,
                                        first_query.included_previous,
                                        "rolling_history",
                                        first_query.utterance_count,
                                    )
                                    if self._config.query_strategy
                                    is RetrievalQueryStrategy.CURRENT_ROLLING
                                    else build_retrieval_query(
                                        history,
                                        repair.repaired_text,
                                        current.language,
                                        self._config.query_strategy,
                                    )
                                )
                                self._log_query(second_query, "repaired_second_pass", generation)
                                (
                                    second,
                                    second_completed,
                                    second_e5_ms,
                                    second_bge_ms,
                                ) = await self._search_and_filter(
                                    second_query.query, candidate_limit
                                )
                                if generation != self._generation:
                                    return
                                second_count = len(second)
                                if second_completed:
                                    results = second
                                    context_source = "repaired_second_pass"
                                    repair_provenance = AppliedRepairProvenance(
                                        raw_text=request.raw_text,
                                        repaired_text=repair.repaired_text,
                                        changes=repair.changes,
                                    )
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                logger.exception(
                                    "Context repaired second pass failed generation=%s", generation
                                )
                                second_completed = False
                                second_count = 0
                    elif proposal_status == "policy_rejected":
                        logger.info(
                            "Context repair rejected generation=%s reason=%s",
                            generation,
                            repair.policy_rejection_reason,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    proposal_status = "provider_error"
                    logger.exception("Context repair provider failed generation=%s", generation)
                finally:
                    if repair_ms is None:
                        repair_ms = (perf_counter() - started) * 1000

            if generation != self._generation:
                return
            logger.info(
                "Context cycle generation=%s first_pass_context_count=%s "
                "first_pass_completed=%s "
                "repair_fallback_triggered=%s repair_provider_invoked=%s proposal_status=%s "
                "repair_changed=%s second_retrieval_executed=%s "
                "second_pass_completed=%s second_pass_context_count=%s "
                "context_source=%s first_e5_ms=%.2f "
                "first_bge_ms=%.2f repair_ms=%s second_e5_ms=%s second_bge_ms=%s",
                generation,
                first_count,
                first_completed,
                fallback_triggered,
                provider_invoked,
                proposal_status,
                repair_changed,
                second_executed,
                second_completed,
                second_count,
                context_source,
                first_e5_ms,
                first_bge_ms,
                repair_ms,
                second_e5_ms,
                second_bge_ms,
            )
            logger.debug("Context updated emit generation=%s", generation)
            event: dict[str, object] = {
                "type": "context.updated",
                "query": query,
                "results": [item.model_dump(mode="json") for item in results],
            }
            if repair_provenance is not None:
                event["transcript_repair"] = repair_provenance.model_dump(
                    mode="json", by_alias=True
                )
            await self._emit(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Context retrieval failed generation=%s", generation)
            if generation == self._generation:
                await self._emit(
                    {"type": "context.error", "message": "Relevant context is unavailable."}
                )

    def _log_query(self, decision: RetrievalQueryDecision, source: str, generation: int) -> None:
        logger.info(
            "Context retrieval query session=%s generation=%s strategy=%s "
            "included_previous=%s decision_reason=%s utterance_count=%s query_source=%s",
            self._session_id,
            generation,
            self._config.query_strategy.value,
            decision.included_previous,
            decision.reason,
            decision.utterance_count,
            source,
        )

    async def _search_and_filter(
        self, query: str, candidate_limit: int
    ) -> tuple[list[object], bool, float, float]:
        started = perf_counter()
        results = await self._search(query, candidate_limit)
        e5_ms = (perf_counter() - started) * 1000
        bge_ms = 0.0
        completed = True
        if self._relevance is not None:
            started = perf_counter()
            status_filter = getattr(self._relevance, "filter_with_status", None)
            if status_filter is not None:
                results, completed = await status_filter(query, results)
            else:
                results = await self._relevance.filter(query, results)
            bge_ms = (perf_counter() - started) * 1000
        return results, completed, e5_ms, bge_ms

    async def _database_search(self, query: str, limit: int) -> list[object]:
        logger.debug("Context database search entered excerpt=%r", query[:120])
        from meeting_copilot_backend.knowledge_database import sessions

        async with sessions() as session:
            return list(await self._retrieval.search(query, limit, session))
