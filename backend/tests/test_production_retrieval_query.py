"""Production query selection and M14C repair use the frozen M15 v1 window."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.retrieval_query_policy import (
    REFERENTIAL_SIGNALS,
    RetrievalQueryStrategy,
    build_retrieval_query,
    has_referential_signal,
)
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


def transcript(text: str, language: str = "en") -> TranscriptResult:
    return TranscriptResult("microphone", text, language, 1000, 10, 0.01)


class Candidate:
    def model_dump(self, *, mode: str) -> dict[str, str]:
        assert mode == "json"
        return {"filename": "orion_09_health.txt"}


class Relevance:
    class config:
        enabled = True
        candidate_k = 5

    def __init__(self, accepted_query: str) -> None:
        self.accepted_query = accepted_query

    async def filter_with_status(self, query: str, candidates: list[Candidate]):
        return (candidates if query == self.accepted_query else []), True


class Repair:
    def __init__(self, repaired_text: str) -> None:
        self.repaired_text = repaired_text
        self.calls: list[RepairRequest] = []

    async def repair(self, request: RepairRequest) -> RepairResult:
        self.calls.append(request)
        return apply_repair_policy(
            request,
            RepairProposal(repaired_text=self.repaired_text, changed=True, confidence=0.99),
        )


async def observed_query(*texts: str, language: str = "en", strategy=None) -> str:
    queries: list[str] = []

    async def search(query: str, _limit: int) -> list[object]:
        queries.append(query)
        return []

    async def emit(_event: dict[str, object]) -> None:
        pass

    config = ContextRetrievalConfig(
        debounce_seconds=0,
        query_strategy=strategy or RetrievalQueryStrategy.REFERENTIAL_PREVIOUS,
    )
    context = MeetingContextRetriever(object(), emit, config, search)
    for text in texts:
        context.add(transcript(text, language))
    assert context._task is not None
    await context._task
    assert len(queries) == 1
    return queries[0]


@pytest.mark.parametrize(
    ("utterances", "language", "expected"),
    [
        (
            ("How healthy is the backend today?", "What is the access token lifetime?"),
            "en",
            "What is the access token lifetime?",
        ),
        (
            ("The access token lifetime is short.", "Can we make it longer?"),
            "en",
            "The access token lifetime is short. Can we make it longer?",
        ),
        (
            ("Срок действия токена сейчас короткий.", "Можно ли сделать его дольше?"),
            "ru",
            "Срок действия токена сейчас короткий. Можно ли сделать его дольше?",
        ),
        (
            ("How healthy is the backend today?", "How long does the access token live?"),
            "en",
            "How long does the access token live?",
        ),
        (
            (
                "The oldest storage topic was MinIO.",
                "The access token lifetime is short.",
                "Can we make it longer?",
            ),
            "en",
            "The access token lifetime is short. Can we make it longer?",
        ),
        (("What is the access token lifetime?",), "en", "What is the access token lifetime?"),
    ],
)
async def test_production_e5_query_is_exact_v1_window(utterances, language, expected) -> None:
    assert await observed_query(*utterances, language=language) == expected


async def test_rollback_reproduces_last_three_utterances() -> None:
    assert await observed_query(
        "Old topic should leave the window.",
        "Backend health is the current topic.",
        "Access token lifetime is another topic.",
        "What endpoint does it use?",
        strategy=RetrievalQueryStrategy.CURRENT_ROLLING,
    ) == (
        "Backend health is the current topic. Access token lifetime is another topic. "
        "What endpoint does it use?"
    )


async def test_repaired_second_pass_rebuilds_query_without_mutating_history(
    caplog: pytest.LogCaptureFixture,
) -> None:
    previous = transcript("The backend health endpoint is important.")
    raw = transcript("How do we check that the pecan is alive?")
    repaired = "How do we check that the backend is alive?"
    first = f"{previous.text} {raw.text}"
    second = f"{previous.text} {repaired}"
    searches: list[str] = []
    events: list[dict[str, object]] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return [Candidate()]

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    repair = Repair(repaired)
    logger = logging.getLogger("meeting_copilot_backend.context")
    logger.addHandler(caplog.handler)
    try:
        context = MeetingContextRetriever(
            object(),
            emit,
            ContextRetrievalConfig(debounce_seconds=0),
            search,
            relevance=Relevance(second),
            repair=repair,
            session_id="meeting-repair",
        )
        context.add(previous)
        context.add(raw)
        assert context._task is not None
        with caplog.at_level("INFO", logger="meeting_copilot_backend.context"):
            await context._task
    finally:
        logger.removeHandler(caplog.handler)

    assert searches == [first, second]
    assert len(repair.calls) == 1
    assert repair.calls[0].raw_text == raw.text
    assert [entry.text for entry in context._entries] == [previous.text, raw.text]
    assert events[0]["query"] == first
    assert "query_source=raw_first_pass" in caplog.text
    assert "query_source=repaired_second_pass" in caplog.text
    assert "session=meeting-repair" in caplog.text
    assert "included_previous=True" in caplog.text
    assert "context_source=repaired_second_pass" in caplog.text
    assert raw.text not in caplog.text


async def test_rollback_repair_retains_legacy_joined_query() -> None:
    previous = "The backend health endpoint is important."
    raw = "How do we check that the pecan is alive?"
    repaired = "How do we check that the backend is alive?"
    first = f"{previous} {raw}"
    second = f"{previous} {repaired}"
    searches: list[str] = []

    async def search(query: str, _limit: int) -> list[Candidate]:
        searches.append(query)
        return [Candidate()]

    async def emit(_event: dict[str, object]) -> None:
        pass

    repair = Repair(second)
    context = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0, query_strategy="current_rolling"),
        search,
        relevance=Relevance(second),
        repair=repair,
    )
    context.add(transcript(previous))
    context.add(transcript(raw))
    assert context._task is not None
    await context._task
    assert searches == [first, second]
    assert [request.raw_text for request in repair.calls] == [first]


async def test_first_pass_with_context_never_calls_repair() -> None:
    previous = "The access token lifetime is short."
    current = "Can we make it longer?"
    query = f"{previous} {current}"
    searches: list[str] = []

    async def search(value: str, _limit: int) -> list[Candidate]:
        searches.append(value)
        return [Candidate()]

    async def emit(_event: dict[str, object]) -> None:
        pass

    repair = Repair("This should never be used.")
    context = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0),
        search,
        relevance=Relevance(query),
        repair=repair,
    )
    context.add(transcript(previous))
    context.add(transcript(current))
    assert context._task is not None
    await context._task
    assert searches == [query]
    assert repair.calls == []


def test_config_rejects_unknown_and_v2_strategies(monkeypatch: pytest.MonkeyPatch) -> None:
    for strategy in ("unknown", "referential_previous_v2"):
        monkeypatch.setenv("RETRIEVAL_QUERY_STRATEGY", strategy)
        with pytest.raises(ValueError, match="RETRIEVAL_QUERY_STRATEGY"):
            ContextRetrievalConfig.from_environment()
    monkeypatch.delenv("RETRIEVAL_QUERY_STRATEGY", raising=False)
    assert (
        ContextRetrievalConfig.from_environment().query_strategy
        is RetrievalQueryStrategy.REFERENTIAL_PREVIOUS
    )
    monkeypatch.setenv("RETRIEVAL_QUERY_STRATEGY", "current_rolling")
    assert (
        ContextRetrievalConfig.from_environment().query_strategy
        is RetrievalQueryStrategy.CURRENT_ROLLING
    )


def test_v1_signals_match_frozen_evaluation_policy() -> None:
    from meeting_copilot_backend.retrieval_query_eval import (
        REFERENTIAL_SIGNALS as FROZEN_SIGNALS,
    )
    from meeting_copilot_backend.retrieval_query_eval import (
        has_referential_signal as evaluated_signal,
    )

    assert REFERENTIAL_SIGNALS == FROZEN_SIGNALS
    for language, signals in REFERENTIAL_SIGNALS.items():
        for signal in signals:
            assert has_referential_signal(f"Can {signal} continue?", language) == evaluated_signal(
                f"Can {signal} continue?", language
            )


def test_production_v1_queries_match_all_frozen_heldout_cases() -> None:
    from meeting_copilot_backend.retrieval_query_eval import (
        Strategy,
        build_query,
        load_manifest,
    )

    heldout = Path(__file__).parents[1] / "data/retrieval_query_eval/heldout_manifest.jsonl"
    cases = load_manifest(heldout)
    assert len(cases) == 32
    for case in cases:
        decision = build_retrieval_query(
            case.history,
            case.current,
            case.language,
            RetrievalQueryStrategy.REFERENTIAL_PREVIOUS,
        )
        assert decision.query == build_query(case, Strategy.REFERENTIAL_PREVIOUS)
