import asyncio
import json
import threading
from collections import deque
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from meeting_copilot_backend import main
from meeting_copilot_backend.audio_ingestion import AudioIngestor, VADConfig
from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.speech_benchmark_trace import (
    SpeechBenchmarkTrace,
    SpeechBenchmarkTraces,
    validate_trace,
)
from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcription import (
    BackendTranscription,
    TranscriptionConfig,
    TranscriptionService,
)


def synthetic_trace(tmp_path: Path, *, queue_capacity: int = 32) -> SpeechBenchmarkTrace:
    ticks = count(0, 1_000_000)
    return SpeechBenchmarkTrace(
        "synthetic-meeting",
        TranscriptionConfig(hotwords="private glossary"),
        {
            "video_url": None,
            "interval_start_seconds": None,
            "interval_end_seconds": None,
            "playback_speed": None,
            "interruptions": [],
        },
        runs_dir=tmp_path,
        queue_capacity=queue_capacity,
        clock_ns=lambda: next(ticks),
    )


def complete_chunk(trace: SpeechBenchmarkTrace, source: str, text: str) -> str:
    chunk_id = trace.next_chunk_id(source)
    trace.record("acoustic.started", source=source, chunk_id=chunk_id)
    trace.record(
        "acoustic.ended",
        source=source,
        chunk_id=chunk_id,
        duration_ms=600,
        boundary_reason="silence",
    )
    trace.record("vad.decision", source=source, chunk_id=chunk_id, accepted=True)
    trace.record(
        "transcription.result",
        source=source,
        chunk_id=chunk_id,
        text=text,
        language="en",
        diagnostics=None,
        transcription_ms=42,
    )
    if text:
        trace.record(
            "quality.decision", source=source, chunk_id=chunk_id, accepted=True, reasons=[]
        )
        trace.record("retrieval.trigger", source=source, chunk_id=chunk_id)
    return chunk_id


def read_events(trace: SpeechBenchmarkTrace) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (trace.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_recorder_is_disabled_by_default(tmp_path: Path) -> None:
    manager = SpeechBenchmarkTraces.from_environment(TranscriptionConfig(), {})
    assert not manager.enabled
    assert manager.acquire("meeting") is None
    manager.record("meeting", "stream.started", source="system")
    assert list(tmp_path.iterdir()) == []


def test_metadata_is_canonicalized_and_does_not_keep_url_query_tokens(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "video_url": "https://www.youtube.com/watch?v=AAAAAAAAAAA&private_token=secret",
                "interval_start_seconds": 15,
                "interval_end_seconds": 315,
                "playback_speed": 1,
                "interruptions": [{"at_seconds": 30, "kind": "pause"}],
            }
        ),
        encoding="utf-8",
    )
    manager = SpeechBenchmarkTraces.from_environment(
        TranscriptionConfig(),
        {"SPEECH_BENCHMARK_TRACE": "true", "SPEECH_BENCHMARK_METADATA_FILE": str(metadata)},
        runs_dir=tmp_path,
    )
    assert manager.enabled
    trace = manager.acquire("meeting")
    assert trace is not None
    manager.release("meeting")
    assert trace.wait_closed()
    manifest = json.loads((trace.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["video"]["video_url"] == "https://www.youtube.com/watch?v=AAAAAAAAAAA"
    assert "secret" not in json.dumps(manifest)


def test_trace_manifest_order_source_and_exact_text(tmp_path: Path) -> None:
    trace = synthetic_trace(tmp_path)
    trace.record("stream.started", source="system")
    trace.record("stream.started", source="microphone")
    first = complete_chunk(trace, "system", "Can we deploy?  Yes.")
    second = complete_chunk(trace, "microphone", "I will check.")
    trace.record("stream.stopped", source="system")
    trace.record("stream.stopped", source="microphone")
    trace.close()
    assert trace.wait_closed()

    manifest = json.loads((trace.run_dir / "manifest.json").read_text(encoding="utf-8"))
    events = read_events(trace)
    assert manifest["version"] == 1
    assert manifest["status"] == "complete"
    assert manifest["audio_recorded"] is False
    assert manifest["stt"]["model_name"] == "base.en"
    assert manifest["stt"]["hotwords_present"] is True
    assert "private glossary" not in json.dumps(manifest)
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert [event["t_ms"] for event in events] == sorted(event["t_ms"] for event in events)
    assert first == "system-000001"
    assert second == "microphone-000002"
    assert [event["text"] for event in events if event["type"] == "transcription.result"] == [
        "Can we deploy?  Yes.",
        "I will check.",
    ]
    assert validate_trace(trace.run_dir)["valid"] is True


class FakeBackend:
    def __init__(self, outcomes: list[BackendTranscription]) -> None:
        self.outcomes = outcomes

    def transcribe(self, _segment: CompletedSpeechSegment) -> BackendTranscription:
        return self.outcomes.pop(0)


class FakeWebSocket:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def send_json(self, event: dict[str, object]) -> None:
        self.events.append(event)


class FakeRetriever:
    def __init__(self) -> None:
        self.added: list[object] = []

    def add(self, result: object) -> None:
        self.added.append(result)


class FakeSessions:
    def __init__(self) -> None:
        self.added: list[str] = []

    def add_utterance(self, _session_id: str, _source: str, text: str) -> None:
        self.added.append(text)


def test_empty_and_rejected_whisper_results_precede_quality_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = synthetic_trace(tmp_path)
    backend = FakeBackend([BackendTranscription("", "en"), BackendTranscription("um", "en")])
    monkeypatch.setattr(main, "transcription_service", TranscriptionService(backend))
    sessions = FakeSessions()
    monkeypatch.setattr(main, "meeting_sessions", sessions)
    websocket = FakeWebSocket()
    retriever = FakeRetriever()
    segment = CompletedSpeechSegment("system", (bytes(640),), 200)

    async def run() -> None:
        for _ in range(2):
            chunk_id = trace.next_chunk_id("system")
            trace.record("acoustic.started", source="system", chunk_id=chunk_id)
            trace.record(
                "acoustic.ended",
                source="system",
                chunk_id=chunk_id,
                duration_ms=200,
                boundary_reason="silence",
            )
            trace.record("vad.decision", source="system", chunk_id=chunk_id, accepted=True)
            await main.emit_transcript(
                websocket, segment, retriever, "synthetic-meeting", trace=trace, chunk_id=chunk_id
            )

    trace.record("stream.started", source="system")
    asyncio.run(run())
    trace.record("stream.stopped", source="system")
    trace.close()
    assert trace.wait_closed()

    events = read_events(trace)
    assert [event["text"] for event in events if event["type"] == "transcription.result"] == [
        "",
        "um",
    ]
    quality = [event for event in events if event["type"] == "quality.decision"]
    assert len(quality) == 1 and quality[0]["accepted"] is False
    assert [event["type"] for event in websocket.events] == ["transcript.completed"]
    assert sessions.added == []
    assert retriever.added == []
    assert validate_trace(trace.run_dir)["valid"] is True


def test_overflow_reports_dropped_events_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unblock = threading.Event()
    original = SpeechBenchmarkTrace._write_manifest

    def delayed_manifest(self: SpeechBenchmarkTrace, status: str) -> None:
        if status == "recording":
            assert unblock.wait(2)
        original(self, status)

    monkeypatch.setattr(SpeechBenchmarkTrace, "_write_manifest", delayed_manifest)
    trace = synthetic_trace(tmp_path, queue_capacity=1)
    trace.record("stream.started", source="system")
    trace.record("stream.stopped", source="system")
    assert trace.dropped_events == 1
    trace.close()
    unblock.set()
    assert trace.wait_closed()
    assert validate_trace(trace.run_dir)["valid"] is False
    assert "dropped 1 events" in validate_trace(trace.run_dir)["errors"][0]


def test_trace_whitelist_rejects_unexpected_document_content(tmp_path: Path) -> None:
    trace = synthetic_trace(tmp_path)
    trace.record("context.updated", result_count=1, document_text="private KB content")
    trace.close()
    assert trace.wait_closed()
    assert trace.dropped_events == 1
    assert "private KB content" not in (trace.run_dir / "trace.jsonl").read_text(encoding="utf-8")


def test_registry_records_existing_suggestion_trigger_without_payload() -> None:
    recorded: list[tuple[str, str, dict[str, object]]] = []
    registry = MeetingSessionRegistry(
        object(),
        artifact_provider=object(),
        trace_event=lambda session, kind, **fields: recorded.append((session, kind, fields)),
    )
    registry._sessions["meeting"] = SimpleNamespace(
        suggestions=SimpleNamespace(context_updated=lambda _results: None),
        connections={},
    )

    async def run() -> None:
        await registry._emit(
            "meeting", {"type": "context.updated", "results": [{"text": "secret"}]}
        )
        await registry._emit("meeting", {"type": "suggestion.started", "generation_id": "g-1"})

    asyncio.run(run())
    assert recorded == [
        ("meeting", "suggestion.trigger", {"context_count": 1}),
        ("meeting", "context.updated", {"result_count": 1}),
        ("meeting", "suggestion.started", {"generation_id": "g-1"}),
    ]
    assert "secret" not in repr(recorded)


def test_writer_failure_does_not_interrupt_transcription(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_manifest(_self: SpeechBenchmarkTrace, _status: str) -> None:
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(SpeechBenchmarkTrace, "_write_manifest", fail_manifest)
    trace = synthetic_trace(tmp_path)
    assert trace.wait_closed()
    assert trace.writer_error == "OSError"
    backend = FakeBackend([BackendTranscription("The backend is built with FastAPI", "en")])
    monkeypatch.setattr(main, "transcription_service", TranscriptionService(backend))
    sessions = FakeSessions()
    monkeypatch.setattr(main, "meeting_sessions", sessions)
    websocket = FakeWebSocket()
    retriever = FakeRetriever()
    segment = CompletedSpeechSegment("system", (bytes(640),), 200)
    asyncio.run(
        main.emit_transcript(
            websocket,
            segment,
            retriever,
            "synthetic-meeting",
            trace=trace,
            chunk_id="system-000001",
        )
    )
    assert [event["type"] for event in websocket.events] == ["transcript.completed"]
    assert sessions.added == ["The backend is built with FastAPI"]
    assert len(retriever.added) == 1


def test_websocket_records_acoustic_and_whisper_events_without_changing_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Decisions:
        def __init__(self) -> None:
            self.values = deque([True] * 8 + [False] * 15)

        def is_speech(self, _frame: bytes) -> bool:
            return self.values.popleft()

    manager = SpeechBenchmarkTraces(TranscriptionConfig(), enabled=True, runs_dir=tmp_path)
    monkeypatch.setattr(main, "benchmark_traces", manager)
    monkeypatch.setattr(
        main,
        "AudioIngestor",
        lambda *, vad_config: AudioIngestor(detector=Decisions(), vad_config=VADConfig("webrtc")),
    )
    monkeypatch.setattr(main, "vad_config", VADConfig("webrtc"))
    monkeypatch.setattr(
        main,
        "transcription_service",
        TranscriptionService(FakeBackend([BackendTranscription("The plan is ready", "en")])),
    )

    class Sessions(FakeSessions):
        async def activate_with_skills(self, *_args: object) -> FakeRetriever:
            return FakeRetriever()

        async def deactivate(self, *_args: object, **_kwargs: object) -> bool:
            return True

    monkeypatch.setattr(main, "meeting_sessions", Sessions())
    observed: list[str] = []
    with TestClient(main.app).websocket_connect("/ws") as websocket:
        websocket.send_json(
            {
                "type": "audio.start",
                "meeting_session_id": "synthetic-meeting",
                "source": "system",
                "format": {"sample_rate": 16000, "channels": 1, "sample_format": "s16le"},
            }
        )
        assert websocket.receive_json()["type"] == "audio.status"
        trace = manager.get("synthetic-meeting")
        assert trace is not None
        for _ in range(23):
            websocket.send_bytes(bytes(640))
        websocket.send_json({"type": "audio.stop"})
        while True:
            event = websocket.receive_json()
            observed.append(event["type"])
            if event["type"] == "audio.stop.completed":
                break
    assert trace.wait_closed()
    assert "speech.started" in observed
    assert "speech.ended" in observed
    assert "transcript.completed" in observed
    assert validate_trace(trace.run_dir)["valid"] is True
    events = read_events(trace)
    assert [event["type"] for event in events if event["type"].startswith("acoustic.")] == [
        "acoustic.started",
        "acoustic.ended",
    ]
    assert next(event["text"] for event in events if event["type"] == "transcription.result") == (
        "The plan is ready"
    )


def test_validator_catches_missing_events_and_time_reversal(tmp_path: Path) -> None:
    trace = synthetic_trace(tmp_path)
    trace.record("stream.started", source="system")
    complete_chunk(trace, "system", "Hello team")
    trace.record("stream.stopped", source="system")
    trace.close()
    assert trace.wait_closed()
    path = trace.run_dir / "trace.jsonl"
    events = read_events(trace)
    events = [event for event in events if event["type"] != "vad.decision"]
    events[-1]["t_ms"] = -1
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    report = validate_trace(trace.run_dir)
    assert report["valid"] is False
    assert any("missing or duplicate vad.decision" in error for error in report["errors"])
    assert any("timestamp reversal" in error for error in report["errors"])
