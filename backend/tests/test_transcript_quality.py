from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcript_quality import (
    TranscriptQualityGate,
    TranscriptQualityReason,
)
from meeting_copilot_backend.transcription import (
    TranscriptionDiagnostics,
    TranscriptResult,
    _aggregate_diagnostics,
)

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Okay.", TranscriptQualityReason.FILLER_ONLY),
        ("Okay. Okay. Okay. Okay. Okay.", TranscriptQualityReason.FILLER_ONLY),
        ("Thank you. Thank you. Okay. Okay.", TranscriptQualityReason.FILLER_ONLY),
        ("Um. Uh. Um. Uh.", TranscriptQualityReason.FILLER_ONLY),
        ("Yes yes yes yes yes yes.", TranscriptQualityReason.FILLER_ONLY),
        ("   ...  ", TranscriptQualityReason.INSUFFICIENT_INFORMATION),
    ],
)
async def test_low_information_transcripts_are_rejected(
    text: str, reason: TranscriptQualityReason
) -> None:
    decision = TranscriptQualityGate().evaluate(text)

    assert not decision.accepted_for_reasoning
    assert reason in decision.reasons


async def test_observed_repeated_whisper_transcript_is_rejected() -> None:
    decision = TranscriptQualityGate().evaluate(
        "Okay. Okay. Okay. Okay. Okay. Okay. So, thank you. Thank you. Okay. Okay."
    )

    assert not decision.accepted_for_reasoning
    assert TranscriptQualityReason.FILLER_ONLY in decision.reasons
    assert TranscriptQualityReason.PATHOLOGICAL_REPETITION in decision.reasons
    assert decision.diagnostics.filler_ratio == 1.0
    assert decision.diagnostics.adjacent_repeat_count >= 2


@pytest.mark.parametrize(
    "text",
    [
        "Okay, let's keep validation in Python.",
        "Right, but what happens if the database transaction fails?",
        "No, no, that's not what I meant.",
        "Thank you, let's move to the authentication issue.",
        "Use PostgreSQL, not SQLite.",
        "Keep validation in Python.",
        "What about authentication?",
        "The deadline is Friday.",
        "Very, very important: keep this transaction atomic.",
        "No, no, we should not move that logic.",
        "We tried Redis twice, but PostgreSQL is still the decision.",
        "We tested it twice twice? Actually, no, only once.",
    ],
)
async def test_meaningful_or_naturally_repeated_transcripts_are_accepted(text: str) -> None:
    decision = TranscriptQualityGate().evaluate(text)

    assert decision.accepted_for_reasoning
    assert decision.reasons == ()


async def test_normalization_is_case_and_punctuation_insensitive() -> None:
    decision = TranscriptQualityGate().evaluate("OKAY! THANK-YOU. Uh?")

    assert not decision.accepted_for_reasoning
    assert decision.diagnostics.normalized_text == "okay thank you uh"


async def test_faster_whisper_diagnostics_are_aggregated_without_filtering() -> None:
    diagnostics = _aggregate_diagnostics(
        [
            SimpleNamespace(
                start=0.0,
                end=1.0,
                no_speech_prob=0.1,
                avg_logprob=-1.0,
                compression_ratio=1.0,
            ),
            SimpleNamespace(
                start=1.0,
                end=3.0,
                no_speech_prob=0.8,
                avg_logprob=-3.0,
                compression_ratio=2.0,
            ),
        ]
    )

    assert diagnostics is not None
    assert diagnostics.segment_count == 2
    assert diagnostics.no_speech_prob == 0.8
    assert diagnostics.avg_logprob == pytest.approx(-7 / 3)
    assert diagnostics.compression_ratio == pytest.approx(5 / 3)


@dataclass
class FakeTranscriptionService:
    results: list[TranscriptResult]

    async def transcribe(self, _segment: CompletedSpeechSegment) -> TranscriptResult:
        return self.results.pop(0)


class FakeWebSocket:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def send_json(self, event: dict[str, object]) -> None:
        self.events.append(event)


class FakeContextRetriever:
    def __init__(self) -> None:
        self.entries: list[TranscriptResult] = []

    def add(self, transcript: TranscriptResult) -> None:
        self.entries.append(transcript)


class FakeMeetingSessions:
    def __init__(self) -> None:
        self.utterances: list[tuple[str | None, str, str]] = []

    def add_utterance(self, session_id: str | None, source: str, text: str) -> None:
        self.utterances.append((session_id, source, text))


def result(text: str) -> TranscriptResult:
    return TranscriptResult(
        source="microphone",
        text=text,
        language="en",
        duration_ms=1_000,
        transcription_ms=20,
        realtime_factor=0.02,
        diagnostics=TranscriptionDiagnostics(1, 0.2, -0.3, 1.1),
    )


def segment() -> CompletedSpeechSegment:
    return CompletedSpeechSegment("microphone", (bytes(640),), 1_000)


async def test_gate_keeps_raw_transcripts_but_forwards_only_reasoning_transcripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main

    transcriptions = FakeTranscriptionService(
        [
            result("Keep validation in Python for the backend."),
            result("Okay. Okay. Okay. Thank you. Okay."),
            result("What should we do about authentication next?"),
        ]
    )
    sessions = FakeMeetingSessions()
    context = FakeContextRetriever()
    websocket = FakeWebSocket()
    monkeypatch.setattr(main, "transcription_service", transcriptions)
    monkeypatch.setattr(main, "meeting_sessions", sessions)

    for _ in range(3):
        await main.emit_transcript(websocket, segment(), context, "meeting-1")

    assert [event["text"] for event in websocket.events] == [
        "Keep validation in Python for the backend.",
        "Okay. Okay. Okay. Thank you. Okay.",
        "What should we do about authentication next?",
    ]
    assert [entry.text for entry in context.entries] == [
        "Keep validation in Python for the backend.",
        "What should we do about authentication next?",
    ]
    assert sessions.utterances == [
        ("meeting-1", "microphone", "Keep validation in Python for the backend."),
        ("meeting-1", "microphone", "What should we do about authentication next?"),
    ]


async def test_rejected_utterance_never_becomes_previous_retrieval_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main
    from meeting_copilot_backend.context_retrieval import (
        ContextRetrievalConfig,
        MeetingContextRetriever,
    )

    previous = "The access token lifetime is short."
    current = "Can we make it longer?"
    monkeypatch.setattr(
        main,
        "transcription_service",
        FakeTranscriptionService(
            [result(previous), result("Okay. Okay. Okay. Thank you. Okay."), result(current)]
        ),
    )
    monkeypatch.setattr(main, "meeting_sessions", FakeMeetingSessions())
    queries: list[str] = []

    async def search(query: str, _limit: int) -> list[object]:
        queries.append(query)
        return []

    async def emit(_event: dict[str, object]) -> None:
        pass

    context = MeetingContextRetriever(
        object(), emit, ContextRetrievalConfig(debounce_seconds=0), search
    )
    websocket = FakeWebSocket()
    for _ in range(3):
        await main.emit_transcript(websocket, segment(), context, "meeting-quality")
        if context._task is not None:
            await context._task

    assert queries == [previous, f"{previous} {current}"]
    assert [entry.text for entry in context._entries] == [previous, current]


async def test_quality_rejection_never_invokes_conditional_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main
    from meeting_copilot_backend.context_retrieval import (
        ContextRetrievalConfig,
        MeetingContextRetriever,
    )
    from meeting_copilot_backend.relevance import RelevanceConfig, RelevanceService
    from meeting_copilot_backend.transcript_repair import RepairRequest, RepairResult

    class ForbiddenRepair:
        async def repair(self, _request: RepairRequest) -> RepairResult:
            pytest.fail("quality-rejected text must never reach repair")

    async def search(_query: str, _limit: int) -> list[object]:
        pytest.fail("quality-rejected text must never reach retrieval")

    async def emit(_event: dict[str, object]) -> None:
        pytest.fail("quality-rejected text must not update context")

    context = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0),
        search,
        relevance=RelevanceService(RelevanceConfig(enabled=True), scorer=object()),
        repair=ForbiddenRepair(),
    )
    websocket = FakeWebSocket()
    sessions = FakeMeetingSessions()
    monkeypatch.setattr(
        main, "transcription_service", FakeTranscriptionService([result("Okay. Okay.")])
    )
    monkeypatch.setattr(main, "meeting_sessions", sessions)
    await main.emit_transcript(websocket, segment(), context, "meeting-1")
    assert websocket.events[0]["type"] == "transcript.completed"
    assert websocket.events[0]["text"] == "Okay. Okay."
    assert sessions.utterances == []
    assert context._task is None


async def test_rejected_transcript_does_not_cancel_existing_context_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main
    from meeting_copilot_backend.context_retrieval import (
        ContextRetrievalConfig,
        MeetingContextRetriever,
    )

    search_started = asyncio.Event()
    allow_search_to_finish = asyncio.Event()
    search_calls: list[str] = []

    async def search(query: str, _limit: int) -> list[object]:
        search_calls.append(query)
        search_started.set()
        await allow_search_to_finish.wait()
        return []

    async def emit(_event: dict[str, object]) -> None:
        return None

    context = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0),
        search,
    )
    context.add(result("Keep validation in Python for the backend."))
    await asyncio.wait_for(search_started.wait(), timeout=1)
    existing_task = context._task

    monkeypatch.setattr(
        main, "transcription_service", FakeTranscriptionService([result("Okay. Okay.")])
    )
    monkeypatch.setattr(main, "meeting_sessions", FakeMeetingSessions())
    await main.emit_transcript(FakeWebSocket(), segment(), context, "meeting-1")

    assert context._task is existing_task
    assert context._generation == 1
    allow_search_to_finish.set()
    assert existing_task is not None
    await existing_task
    assert search_calls == ["Keep validation in Python for the backend."]


async def test_rejected_transcript_does_not_replace_existing_relevant_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main
    from meeting_copilot_backend.context_retrieval import (
        ContextRetrievalConfig,
        MeetingContextRetriever,
    )

    class SearchResult:
        def model_dump(self, *, mode: str) -> dict[str, str]:
            assert mode == "json"
            return {"text": "Existing relevant context"}

    events: list[dict[str, object]] = []

    async def search(_query: str, _limit: int) -> list[object]:
        return [SearchResult()]

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    context = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0),
        search,
    )
    context.add(result("Keep validation in Python for the backend."))
    assert context._task is not None
    await context._task

    monkeypatch.setattr(
        main, "transcription_service", FakeTranscriptionService([result("Okay. Okay.")])
    )
    monkeypatch.setattr(main, "meeting_sessions", FakeMeetingSessions())
    await main.emit_transcript(FakeWebSocket(), segment(), context, "meeting-1")
    await asyncio.sleep(0)

    assert len(events) == 1
    assert events[0]["type"] == "context.updated"
    assert events[0]["results"] == [{"text": "Existing relevant context"}]
