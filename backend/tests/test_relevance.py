"""Deterministic production relevance tests; no model loads, database, or network."""

import asyncio
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.knowledge_schemas import SearchRequest, SearchResult
from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.relevance import RelevanceConfig, RelevanceService
from meeting_copilot_backend.suggestions import SuggestionConfig, SuggestionResponse
from meeting_copilot_backend.transcription import TranscriptResult


def candidates() -> list[SearchResult]:
    return [
        SearchResult(
            document_id=UUID(int=index + 1),
            chunk_id=UUID(int=index + 10),
            filename=f"{letter}.txt",
            chunk_index=0,
            page_number=None,
            section=None,
            text=f"private chunk {letter}",
            similarity=0.9 - index * 0.1,
        )
        for index, letter in enumerate("ABCDE")
    ]


class FakeScorer:
    def __init__(self, scores=None, failures=0):
        self.scores = scores if scores is not None else [-5, 2, -4, 7, 1]
        self.failures = failures
        self.calls = []

    def score(self, pairs):
        self.calls.append(pairs)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("deliberate inference error")
        return self.scores[: len(pairs)]


@pytest.mark.parametrize(
    "env",
    [
        {"RELEVANCE_CANDIDATE_K": "2"},
        {"RELEVANCE_MAX_CONTEXT": "0"},
        {"RELEVANCE_THRESHOLD": "nan"},
        {"RELEVANCE_THRESHOLD": "inf"},
        {"RELEVANCE_DEVICE": "cuda"},
        {"RELEVANCE_MODEL_ID": "another-model"},
        {"RELEVANCE_MODEL_LOCAL_ONLY": "false"},
        {"RELEVANCE_ENABLED": "maybe"},
    ],
)
def test_invalid_configuration_fails_explicitly(env):
    with pytest.raises(ValueError):
        RelevanceConfig.from_environment(env)


def test_portable_defaults_and_explicit_environment(tmp_path):
    portable = RelevanceConfig.from_environment({})
    assert portable == RelevanceConfig()
    assert not portable.enabled
    assert portable.model_id == "BAAI/bge-reranker-v2-m3"
    assert (portable.threshold, portable.candidate_k, portable.max_context) == (-1.8, 5, 3)
    config = RelevanceConfig.from_environment(
        {
            "RELEVANCE_ENABLED": "true",
            "RELEVANCE_MODEL_PATH": str(tmp_path),
            "RELEVANCE_THRESHOLD": "1.5",
            "RELEVANCE_CANDIDATE_K": "8",
            "RELEVANCE_MAX_CONTEXT": "2",
        }
    )
    assert config.enabled and config.model_path == tmp_path
    assert (config.threshold, config.candidate_k, config.max_context) == (1.5, 8, 2)


def test_local_hq_example_resolves_bge_configuration(tmp_path):
    content = (Path(__file__).parents[2] / ".env.local.example").read_text()
    env = {
        key: value.strip('"').replace("$HOME", str(tmp_path))
        for line in content.splitlines()
        if line.startswith("RELEVANCE_")
        for key, value in [line.split("=", 1)]
    }
    config = RelevanceConfig.from_environment(env)
    assert config.enabled
    assert config.model_id == "BAAI/bge-reranker-v2-m3"
    assert config.model_path == tmp_path / ".meeting-copilot/models/bge-reranker-v2-m3"
    assert config.local_only and config.device == "cpu"
    assert (config.threshold, config.candidate_k, config.max_context) == (-1.8, 5, 3)


def test_portable_example_keeps_relevance_disabled():
    content = (Path(__file__).parents[2] / ".env.example").read_text()
    assert "RELEVANCE_ENABLED=false" in content.splitlines()
    assert "RELEVANCE_MODEL_ID=BAAI/bge-reranker-v2-m3" in content.splitlines()
    assert "RELEVANCE_THRESHOLD=-1.8" in content.splitlines()


@pytest.mark.anyio
async def test_disabled_returns_original_candidates_without_scoring_or_truncation():
    scorer = FakeScorer()
    service = RelevanceService(RelevanceConfig(), scorer)
    original = candidates()
    assert await service.filter("query", original) is original
    assert not scorer.calls


@pytest.mark.anyio
async def test_filters_one_batch_preserves_e5_order_similarity_and_input(caplog, monkeypatch):
    target = logging.getLogger("meeting_copilot_backend.relevance")
    # The application console logger deliberately does not propagate to pytest's root handler.
    monkeypatch.setattr(target, "handlers", [*target.handlers, caplog.handler])
    scorer = FakeScorer()
    service = RelevanceService(RelevanceConfig(enabled=True), scorer)
    original = candidates()
    snapshot = [item.model_dump() for item in original]
    with caplog.at_level("INFO", logger="meeting_copilot_backend.relevance"):
        found = await service.filter("private transcript", original)
    assert [item.filename for item in found] == ["B.txt", "D.txt", "E.txt"]
    assert found == [original[1], original[3], original[4]]
    assert found[0].similarity == pytest.approx(0.8)  # Not relevance score +2.
    assert [item.model_dump() for item in original] == snapshot
    assert len(scorer.calls) == 1 and len(scorer.calls[0]) == 5
    assert "candidate_count=5 accepted_count=3" in caplog.text
    assert "model_id=BAAI/bge-reranker-v2-m3" in caplog.text
    assert "rejected_count=2 below_threshold_count=2 threshold=-1.8" in caplog.text
    assert "inference_ms=" in caplog.text
    assert "min_score=-5.0000 max_score=7.0000" in caplog.text
    assert "private transcript" not in caplog.text and "private chunk" not in caplog.text


@pytest.mark.anyio
async def test_candidate_logs_preserve_e5_order_and_raw_score_semantics(monkeypatch):
    target = logging.getLogger("meeting_copilot_backend.relevance")
    captured = []

    class Capture(logging.Handler):
        def emit(self, record):
            captured.append(record)

    monkeypatch.setattr(target, "handlers", [Capture()])
    monkeypatch.setattr(target, "propagate", False)
    monkeypatch.setattr(target, "level", logging.INFO)
    original = candidates()
    scores = [-1.8, -1.8001, 5.0, 4.0, 3.0]
    service = RelevanceService(RelevanceConfig(enabled=True), FakeScorer(scores))

    found = await service.filter("private transcript", original)

    records = [
        record.getMessage()
        for record in captured
        if record.name == target.name and record.getMessage().startswith("Relevance candidate ")
    ]
    assert len(records) == len(original)
    fields = [dict(part.split("=", 1) for part in message.split()[2:]) for message in records]
    assert [int(row["candidate_index"]) for row in fields] == [1, 2, 3, 4, 5]
    assert [row["document_id"] for row in fields] == [str(item.document_id) for item in original]
    assert [float(row["similarity"]) for row in fields] == pytest.approx(
        [item.similarity for item in original]
    )
    assert [float(row["relevance_score"]) for row in fields] == scores
    assert [float(row["threshold"]) for row in fields] == [-1.8] * len(original)
    assert [row["accepted"] for row in fields] == ["true", "false", "true", "true", "true"]
    assert [item.filename for item in found] == ["A.txt", "C.txt", "D.txt"]
    logged = "\n".join(record.getMessage() for record in captured)
    assert "candidate_count=5 accepted_count=3" in logged
    assert "private transcript" not in logged
    assert all(item.text not in logged for item in original)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([-1.81, -2, -3, -4, -5], []),
        ([-1.8, -1.80001, -2, -3, -4], ["A.txt"]),
        ([-5, -3, -2, -6, -1.8], ["E.txt"]),
        ([1, 9, 8, 7, 6], ["A.txt", "B.txt", "C.txt"]),
    ],
)
async def test_bge_threshold_boundary_rank_five_and_max_context(scores, expected):
    service = RelevanceService(RelevanceConfig(enabled=True), FakeScorer(scores))
    assert [item.filename for item in await service.filter("query", candidates())] == expected


@pytest.mark.anyio
async def test_custom_threshold_not_hardcoded_and_empty_does_not_call_model():
    scorer = FakeScorer([1, 2, 3, 4, 5])
    service = RelevanceService(RelevanceConfig(enabled=True, threshold=4, max_context=1), scorer)
    assert await service.filter("query", []) == []
    assert not scorer.calls
    assert [item.filename for item in await service.filter("query", candidates())] == ["D.txt"]


@pytest.mark.anyio
@pytest.mark.parametrize("scores", [[1], [float("nan")] * 5, [[1]] * 5])
async def test_invalid_output_fails_closed(scores):
    service = RelevanceService(RelevanceConfig(enabled=True), FakeScorer(scores))
    assert await service.filter("query", candidates()) == []


@pytest.mark.anyio
async def test_inference_failure_is_recoverable_and_never_returns_raw_fallback():
    service = RelevanceService(RelevanceConfig(enabled=True), FakeScorer(failures=1))
    assert await service.filter("query", candidates()) == []
    assert len(await service.filter("later query", candidates())) == 3


@pytest.mark.anyio
@pytest.mark.parametrize(("enabled", "fail_first"), [(False, False), (True, False), (True, True)])
async def test_session_context_suggestions_wiring_and_later_processing(enabled, fail_first):
    service = RelevanceService(
        RelevanceConfig(enabled=enabled), FakeScorer(failures=int(fail_first))
    )
    registry = MeetingSessionRegistry(object(), relevance=service)
    events, requests, limits = [], [], []
    original = candidates()

    async def emit(event):
        events.append(event)

    async def search(query, limit):
        limits.append(limit)
        return original[:limit]

    class CaptureGenerator:
        async def generate(self, request):
            requests.append(request)
            return SuggestionResponse()

    connection = object()
    retriever = registry.activate("meeting", "microphone", connection, emit)
    state = registry._sessions["meeting"]
    retriever._config = ContextRetrievalConfig(debounce_seconds=0)
    retriever._search = search
    state.suggestions._generator = CaptureGenerator()
    state.suggestions._config = SuggestionConfig(debounce_seconds=0)
    for index in range(2):
        phrase = f"Meaningful meeting discussion sentence {index}"
        registry.add_utterance("meeting", "microphone", phrase)
        retriever.add(TranscriptResult("microphone", phrase, "en", 1000, 10, 0.01))
        await retriever._task
        await state.suggestions._task
    assert limits == ([5, 5] if enabled else [3, 3])
    context = [event["results"] for event in events if event["type"] == "context.updated"]
    expected = [
        original[index].model_dump(mode="json") for index in ([1, 3, 4] if enabled else [0, 1, 2])
    ]
    assert context[0] == ([] if fail_first else expected)
    assert context[1] == expected
    assert [request.context_results for request in requests] == context
    assert not any(event["type"] == "context.error" for event in events)
    await registry.deactivate("meeting", "microphone", connection)


@pytest.mark.anyio
async def test_raw_kb_search_does_not_use_relevance(monkeypatch):
    from meeting_copilot_backend import main

    original = candidates()
    received = []

    class RawSearch:
        async def search(self, query, limit, session):
            received.append((query, limit))
            return original

    monkeypatch.setattr(main, "retrieval_service", RawSearch())
    found = await main.search_knowledge(SearchRequest(query="raw semantic query"), object())
    assert found is original and received == [("raw semantic query", 5)]
    assert "relevance_score" not in found[0].model_dump()


@pytest.mark.anyio
async def test_lazy_local_cpu_model_loads_once_and_concurrent_operations_are_serialized(
    tmp_path, monkeypatch
):
    created, predictions = [], []
    identity = object()

    class FakeModel:
        def __init__(self, source, **kwargs):
            created.append((source, kwargs))
            self.config = SimpleNamespace(num_labels=1)

        def predict(self, pairs, **kwargs):
            predictions.append((pairs, kwargs))
            return [0.0] * len(pairs)

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(nn=SimpleNamespace(Identity=lambda: identity))
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeModel)
    )
    service = RelevanceService(RelevanceConfig(enabled=True, model_path=tmp_path))
    assert not created
    await asyncio.gather(*(service.filter("query", candidates()) for _ in range(3)))
    assert created == [
        (
            str(tmp_path.resolve()),
            {
                "device": "cpu",
                "local_files_only": True,
                "max_length": 512,
                "activation_fn": identity,
            },
        )
    ]
    assert len(predictions) == 3
    assert all(
        len(pairs) == kwargs["batch_size"] == 5 and not kwargs["apply_softmax"]
        for pairs, kwargs in predictions
    )


@pytest.mark.anyio
async def test_missing_local_model_fails_closed_without_import_or_network(tmp_path):
    service = RelevanceService(RelevanceConfig(enabled=True, model_path=tmp_path / "missing"))
    assert await service.filter("query", candidates()) == []


@pytest.mark.anyio
async def test_cancellation_does_not_release_native_inference_mutex_early():
    loop = asyncio.get_running_loop()
    first_entered, second_attempted = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    worker_count_lock = threading.Lock()
    calls = []

    class BlockingScorer:
        def score(self, pairs):
            calls.append(pairs)
            if len(calls) == 1:
                loop.call_soon_threadsafe(first_entered.set)
                if not release.wait(timeout=5):
                    raise TimeoutError("test release missing")
            return [1] * len(pairs)

    class ObservedService(RelevanceService):
        attempts = 0

        def _score_batch(self, pairs):
            with worker_count_lock:
                self.attempts += 1
                if self.attempts == 2:
                    loop.call_soon_threadsafe(second_attempted.set)
            return super()._score_batch(pairs)

    service = ObservedService(RelevanceConfig(enabled=True), BlockingScorer())
    first = asyncio.create_task(service.filter("first query", candidates()))
    second = None
    try:
        await asyncio.wait_for(first_entered.wait(), timeout=2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(service.filter("second query", candidates()))
        await asyncio.wait_for(second_attempted.wait(), timeout=2)
        assert len(calls) == 1  # Second worker reached the mutex, not the scorer.
        release.set()
        assert len(await asyncio.wait_for(second, timeout=2)) == 3
        assert len(calls) == 2
    finally:
        release.set()
        if second is not None:
            await asyncio.gather(second, return_exceptions=True)


def test_local_launcher_enables_gate_and_respects_flag_override():
    content = (Path(__file__).parents[2] / "scripts/run-local.sh").read_text()
    for name, value in [
        ("ENABLED", "true"),
        ("MODEL_ID", "BAAI/bge-reranker-v2-m3"),
        ("THRESHOLD", "-1.8"),
        ("CANDIDATE_K", "5"),
        ("MAX_CONTEXT", "3"),
    ]:
        assert f'export RELEVANCE_{name}="${{RELEVANCE_{name}:-{value}}}"' in content
    assert "${HOME}/.meeting-copilot/models/bge-reranker-v2-m3" in content


@pytest.mark.anyio
async def test_stale_gate_result_cannot_overwrite_newer_context():
    first_started, release_first = asyncio.Event(), asyncio.Event()
    events = []
    original = candidates()

    class SlowRelevance:
        config = RelevanceConfig(enabled=True)
        calls = 0

        async def filter(self, query, results):
            self.calls += 1
            if self.calls == 1:
                first_started.set()
                try:
                    await release_first.wait()
                except asyncio.CancelledError:
                    await release_first.wait()  # Force old completion AFTER the new result.
                return [original[0]]
            return [original[1]]

    async def search(query, limit):
        assert limit == 5
        return original

    async def emit(event):
        events.append(event)

    retriever = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0),
        search,
        relevance=SlowRelevance(),
    )
    retriever.add(
        TranscriptResult("microphone", "First meaningful meeting discussion", "en", 1, 1, 1)
    )
    first_task = retriever._task
    await asyncio.wait_for(first_started.wait(), timeout=2)
    retriever.add(TranscriptResult("system", "New meaningful meeting discussion", "en", 1, 1, 1))
    try:
        await retriever._task
        assert len(events) == 1
        assert events[0]["results"][0]["filename"] == "B.txt"
    finally:
        release_first.set()
        await first_task
        await retriever.close()
    assert len(events) == 1
