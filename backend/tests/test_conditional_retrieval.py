"""M14C fallback uses guarded text only after a completed, empty relevance pass."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.relevance import RelevanceConfig, RelevanceService
from meeting_copilot_backend.transcript_repair import (
    RepairProposal,
    RepairRequest,
    RepairResult,
    apply_repair_policy,
)
from meeting_copilot_backend.transcription import TranscriptResult

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def context_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Capture the app's context logger even when main disables propagation."""
    logger = logging.getLogger("meeting_copilot_backend.context")
    logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)


@dataclass(frozen=True)
class Candidate:
    filename: str
    text: str
    similarity: float = 0.8

    def model_dump(self, *, mode: str) -> dict[str, str | float]:
        assert mode == "json"
        return {"filename": self.filename, "text": self.text, "similarity": self.similarity}


class FakeRelevance:
    config = RelevanceConfig(enabled=True)

    def __init__(self, accepted_queries: set[str], *, completed: bool = True) -> None:
        self.accepted_queries = accepted_queries
        self.completed = completed
        self.calls: list[tuple[str, int]] = []

    async def filter_with_status(
        self, query: str, candidates: list[Candidate]
    ) -> tuple[list[Candidate], bool]:
        self.calls.append((query, len(candidates)))
        return (candidates if query in self.accepted_queries else []), self.completed


class FakeRepair:
    def __init__(self, proposal: RepairProposal | Exception | None = None) -> None:
        self.proposal = proposal
        self.calls: list[RepairRequest] = []

    async def repair(self, request: RepairRequest) -> RepairResult:
        self.calls.append(request)
        if isinstance(self.proposal, Exception):
            raise self.proposal
        proposal = self.proposal or RepairProposal(
            repaired_text=request.raw_text, changed=False, confidence=0.99
        )
        return apply_repair_policy(request, proposal)


def transcript(text: str, language: str = "en") -> TranscriptResult:
    return TranscriptResult("microphone", text, language, 1000, 10, 0.01)


def retriever(
    search,
    emit,
    relevance,
    repair,
    *,
    timeout: float = 1,
) -> MeetingContextRetriever:
    return MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0),
        search,
        relevance=relevance,
        repair=repair,
        repair_timeout_seconds=timeout,
    )


@pytest.mark.parametrize(
    ("raw", "repaired", "language", "filename", "from_text", "to_text"),
    [
        (
            "How do we check that the pecan is alive?",
            "How do we check that the backend is alive?",
            "en",
            "ORION-09",
            "pecan",
            "backend",
        ),
        (
            "Content обращается к FastAPI после входа пользователя.",
            "Frontend обращается к FastAPI после входа пользователя.",
            "ru",
            "ORION-04",
            "Content",
            "Frontend",
        ),
    ],
)
async def test_accepted_repair_runs_one_gated_second_pass_without_mutating_raw(
    raw: str,
    repaired: str,
    language: str,
    filename: str,
    from_text: str,
    to_text: str,
    context_logs: pytest.LogCaptureFixture,
) -> None:
    searches: list[tuple[str, int]] = []
    events: list[dict[str, object]] = []
    candidate = Candidate(filename, "Grounded KB content")

    async def search(query: str, limit: int) -> list[Candidate]:
        searches.append((query, limit))
        return [candidate] if query == repaired else []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair(RepairProposal(repaired_text=repaired, changed=True, confidence=0.01))
    relevance = FakeRelevance({repaired})
    context = retriever(search, emit, relevance, repair)
    original = transcript(raw, language)
    with context_logs.at_level("INFO", logger="meeting_copilot_backend.context"):
        context.add(original)
        assert context._task is not None
        await context._task

    assert searches == [(raw, 5), (repaired, 5)]
    assert relevance.calls == [(raw, 0), (repaired, 1)]
    assert len(repair.calls) == 1
    assert repair.calls[0].raw_text == raw
    assert repair.calls[0].language == language
    assert original.text == raw and context._entries[-1] is original
    assert events == [
        {
            "type": "context.updated",
            "query": raw,
            "results": [candidate.model_dump(mode="json")],
            "transcript_repair": {
                "applied": True,
                "raw_text": raw,
                "repaired_text": repaired,
                "changes": [{"from": from_text, "to": to_text, "type": "text_edit"}],
                "proposal_status": "accepted",
                "query_source": "repaired_second_pass",
            },
        }
    ]
    assert "context_source=repaired_second_pass" in context_logs.text
    assert "second_retrieval_executed=True" in context_logs.text


async def test_first_pass_context_skips_repair_and_second_pass(
    context_logs: pytest.LogCaptureFixture,
) -> None:
    raw = "Backend написан на FastAPI."
    searches: list[str] = []
    events: list[dict[str, object]] = []
    candidate = Candidate("ORION-04", "Backend API facts")

    async def search(query: str, limit: int) -> list[Candidate]:
        searches.append(query)
        assert limit == 5
        return [candidate]

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair(AssertionError("repair must not run"))
    context = retriever(search, emit, FakeRelevance({raw}), repair)
    with context_logs.at_level("INFO", logger="meeting_copilot_backend.context"):
        context.add(transcript(raw, "ru"))
        assert context._task is not None
        await asyncio.wait_for(context._task, timeout=1)
    assert searches == [raw]
    assert repair.calls == []
    assert events[0]["results"] == [candidate.model_dump(mode="json")]
    assert "transcript_repair" not in events[0]
    assert "context_source=first_pass" in context_logs.text
    assert "repair_provider_invoked=False" in context_logs.text


@pytest.mark.parametrize(
    "raw",
    ["How long does this service live?", "Давайте проверим очередь Redis пока работает Celery."],
)
async def test_unchanged_repair_never_retrieves_again(raw: str) -> None:
    searches: list[str] = []
    events: list[dict[str, object]] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return [Candidate("ORION-08", "Redis and Celery")] if "Redis" in query else []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair()
    context = retriever(search, emit, FakeRelevance(set()), repair)
    context.add(transcript(raw, "ru" if "Redis" in raw else "en"))
    assert context._task is not None
    await context._task
    assert searches == [raw]
    assert len(repair.calls) == 1
    assert events[0]["results"] == []
    assert "transcript_repair" not in events[0]


async def test_unsafe_ambiguous_proposal_is_rejected_despite_high_confidence(
    context_logs: pytest.LogCaptureFixture,
) -> None:
    raw = "How long does it live?"
    searches: list[str] = []
    events: list[dict[str, object]] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair(
        RepairProposal(
            repaired_text="How long does access token live?", changed=True, confidence=0.99
        )
    )
    context = retriever(search, emit, FakeRelevance(set()), repair)
    with context_logs.at_level("INFO", logger="meeting_copilot_backend.context"):
        context.add(transcript(raw))
        assert context._task is not None
        await context._task
    assert searches == [raw]
    assert events[0]["query"] == raw and events[0]["results"] == []
    assert "transcript_repair" not in events[0]
    assert "proposal_status=policy_rejected" in context_logs.text


@pytest.mark.parametrize("failure", [RuntimeError("offline"), TimeoutError("timed out")])
async def test_provider_failure_fails_open(
    failure: Exception, context_logs: pytest.LogCaptureFixture
) -> None:
    raw = "How do we check that the pecan is alive?"
    searches: list[str] = []
    events: list[dict[str, object]] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    context = retriever(search, emit, FakeRelevance(set()), FakeRepair(failure))
    with context_logs.at_level("INFO", logger="meeting_copilot_backend.context"):
        context.add(transcript(raw))
        assert context._task is not None
        await context._task
    assert searches == [raw]
    assert events == [{"type": "context.updated", "query": raw, "results": []}]
    assert "proposal_status=provider_error" in context_logs.text


async def test_provider_timeout_is_bounded_and_fails_open() -> None:
    raw = "How do we check that the pecan is alive?"
    events: list[dict[str, object]] = []
    searches: list[str] = []

    class HangingRepair:
        async def repair(self, _request: RepairRequest) -> RepairResult:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    context = retriever(search, emit, FakeRelevance(set()), HangingRepair(), timeout=0.01)
    context.add(transcript(raw))
    assert context._task is not None
    await asyncio.wait_for(context._task, timeout=1)
    assert searches == [raw]
    assert events == [{"type": "context.updated", "query": raw, "results": []}]


async def test_malformed_provider_result_cannot_replace_raw_or_trigger_second_pass() -> None:
    raw = "How do we check that the pecan is alive?"
    searches: list[str] = []
    events: list[dict[str, object]] = []

    class MalformedRepair:
        async def repair(self, _request: RepairRequest) -> RepairResult:
            return RepairResult(
                raw_text="mutated raw",
                repaired_text="mutated raw",
                changed=False,
                confidence=0.9,
                changes=[],
            )

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    context = retriever(search, emit, FakeRelevance(set()), MalformedRepair())
    original = transcript(raw)
    context.add(original)
    assert context._task is not None
    await context._task
    assert searches == [raw]
    assert events == [{"type": "context.updated", "query": raw, "results": []}]
    assert original.text == raw


async def test_second_pass_must_pass_bge_and_never_recurses() -> None:
    raw = "How do we check that the pecan is alive?"
    repaired = "How do we check that the backend is alive?"
    searches: list[tuple[str, int]] = []
    events: list[dict[str, object]] = []

    class RejectingScorer:
        def __init__(self) -> None:
            self.pairs: list[tuple[str, str]] = []

        def score(self, pairs: list[tuple[str, str]]) -> list[float]:
            self.pairs.extend(pairs)
            return [-2.1 for _ in pairs]

    scorer = RejectingScorer()
    relevance = RelevanceService(RelevanceConfig(enabled=True), scorer)

    async def search(query: str, limit: int) -> list[Candidate]:
        searches.append((query, limit))
        return [Candidate("ORION-09", "Health context")]

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair(RepairProposal(repaired_text=repaired, changed=True, confidence=0.99))
    context = retriever(search, emit, relevance, repair)
    context.add(transcript(raw))
    assert context._task is not None
    await context._task
    assert searches == [(raw, 5), (repaired, 5)]
    assert scorer.pairs == [(raw, "Health context"), (repaired, "Health context")]
    assert len(repair.calls) == 1
    assert events == [
        {
            "type": "context.updated",
            "query": raw,
            "results": [],
            "transcript_repair": {
                "applied": True,
                "raw_text": raw,
                "repaired_text": repaired,
                "changes": [{"from": "pecan", "to": "backend", "type": "text_edit"}],
                "proposal_status": "accepted",
                "query_source": "repaired_second_pass",
            },
        }
    ]


async def test_repaired_referential_query_and_later_normal_result() -> None:
    previous = "We discussed the service health endpoint."
    raw = "What is the pecan health endpoint for it?"
    repaired = "What is the backend health endpoint for it?"
    later = "What is the FastAPI health endpoint?"
    first_query = f"{previous} {raw}"
    second_query = f"{previous} {repaired}"
    searches: list[str] = []
    events: list[dict[str, object]] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        if query in {second_query, later}:
            return [Candidate("ORION-09", "Health context")]
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair(RepairProposal(repaired_text=repaired, changed=True, confidence=0.9))
    context = retriever(search, emit, FakeRelevance({second_query, later}), repair)
    context.add(transcript(previous))
    assert context._task is not None
    await context._task
    context.add(transcript(raw))
    assert context._task is not None
    await context._task
    assert searches[-2:] == [first_query, second_query]
    assert repair.calls[-1].raw_text == raw
    assert events[-1]["query"] == first_query
    provenance = events[-1]["transcript_repair"]
    assert isinstance(provenance, dict)
    assert provenance["raw_text"] == raw
    assert provenance["repaired_text"] == repaired
    assert [entry.text for entry in context._entries] == [previous, raw]

    context.add(transcript(later))
    assert context._task is not None
    await context._task
    assert searches[-1] == later
    assert events[-1]["query"] == later
    assert "transcript_repair" not in events[-1]
    assert [entry.text for entry in context._entries] == [previous, raw, later]


async def test_relevance_scorer_failure_does_not_trigger_repair() -> None:
    raw = "How do we check that the pecan is alive?"
    events: list[dict[str, object]] = []
    searches: list[str] = []

    class BrokenScorer:
        def score(self, _pairs: list[tuple[str, str]]) -> list[float]:
            raise RuntimeError("scorer offline")

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return [Candidate("ORION-09", "Health context")]

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair()
    context = retriever(
        search, emit, RelevanceService(RelevanceConfig(enabled=True), BrokenScorer()), repair
    )
    context.add(transcript(raw))
    assert context._task is not None
    await context._task
    assert searches == [raw]
    assert repair.calls == []
    assert events[0]["results"] == []


async def test_first_search_failure_does_not_trigger_repair() -> None:
    events: list[dict[str, object]] = []

    async def search(_query: str, _limit: int) -> list[Candidate]:
        raise RuntimeError("E5 unavailable")

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair()
    context = retriever(search, emit, FakeRelevance(set()), repair)
    context.add(transcript("How do we check that the pecan is alive?"))
    assert context._task is not None
    await context._task
    assert repair.calls == []
    assert events == [{"type": "context.error", "message": "Relevant context is unavailable."}]


async def test_second_search_failure_preserves_normal_no_context() -> None:
    raw = "How do we check that the pecan is alive?"
    repaired = "How do we check that the backend is alive?"
    searches: list[str] = []
    events: list[dict[str, object]] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        if query == repaired:
            raise RuntimeError("second search failed")
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = FakeRepair(RepairProposal(repaired_text=repaired, changed=True, confidence=0.9))
    context = retriever(search, emit, FakeRelevance(set()), repair)
    context.add(transcript(raw))
    assert context._task is not None
    await context._task
    assert searches == [raw, repaired]
    assert events == [{"type": "context.updated", "query": raw, "results": []}]


@pytest.mark.parametrize("blocked_stage", ["first", "repair", "second"])
async def test_stale_cycle_cannot_emit_after_newer_result(blocked_stage: str) -> None:
    raw = "How do we check that the pecan is alive?"
    repaired = "How do we check that the backend is alive?"
    entered = asyncio.Event()
    release = asyncio.Event()
    events: list[dict[str, object]] = []
    searches: list[str] = []

    async def block_ignoring_cancellation() -> None:
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        if blocked_stage == "first" and query == raw:
            await block_ignoring_cancellation()
        if blocked_stage == "second" and query == repaired:
            await block_ignoring_cancellation()
        if "newer" in query:
            return [Candidate("ORION-04", "New context")]
        return []

    class BlockingRepair(FakeRepair):
        async def repair(self, request: RepairRequest) -> RepairResult:
            if blocked_stage == "repair":
                await block_ignoring_cancellation()
            return await super().repair(request)

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = BlockingRepair(RepairProposal(repaired_text=repaired, changed=True, confidence=0.99))
    relevance = FakeRelevance({"newer meaningful discussion words"})
    context = retriever(search, emit, relevance, repair)
    context.add(transcript(raw))
    old_task = context._task
    assert old_task is not None
    await asyncio.wait_for(entered.wait(), timeout=1)
    context.add(transcript("newer meaningful discussion words"))
    new_task = context._task
    assert new_task is not None
    await new_task
    release.set()
    await old_task
    assert len(events) == 1
    assert events[0]["query"] == "newer meaningful discussion words"
    assert events[0]["results"] == [Candidate("ORION-04", "New context").model_dump(mode="json")]
    assert "transcript_repair" not in events[0]
    assert len(searches) == (2 if blocked_stage != "second" else 3)


async def test_session_close_invalidates_slow_repair() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    events: list[dict[str, object]] = []

    class SlowRepair(FakeRepair):
        async def repair(self, request: RepairRequest) -> RepairResult:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return await super().repair(request)

    async def search(_query: str, _limit: int) -> list[Candidate]:
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = SlowRepair(
        RepairProposal(
            repaired_text="How do we check that the backend is alive?",
            changed=True,
            confidence=0.99,
        )
    )
    context = retriever(search, emit, FakeRelevance(set()), repair)
    context.add(transcript("How do we check that the pecan is alive?"))
    await asyncio.wait_for(started.wait(), timeout=1)
    closing = asyncio.create_task(context.close())
    await asyncio.sleep(0)
    release.set()
    await closing
    assert events == []


async def test_disabled_relevance_does_not_start_repair_fallback() -> None:
    raw = "How do we check that the pecan is alive?"
    searches: list[str] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return []

    async def emit(_event: dict[str, object]) -> None:
        return None

    repair = FakeRepair()
    context = retriever(search, emit, None, repair)
    context.add(transcript(raw))
    assert context._task is not None
    await context._task
    assert searches == [raw]
    assert repair.calls == []
