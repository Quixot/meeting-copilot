"""Final-source persistence ordering without database or model loading."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from meeting_copilot_backend.meeting_artifacts import MeetingArtifact
from meeting_copilot_backend.meeting_history import PersistedMeeting
from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcription import TranscriptResult

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


class RecordingHistory:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.records: dict[str, PersistedMeeting] = {}

    async def finalize(self, session_id, started_at, ended_at, utterances, *, generate_artifact):
        self.calls.append(("finalize", session_id, tuple(utterances), generate_artifact))
        if session_id in self.records:
            return PersistedMeeting(self.records[session_id].id, False)
        record = PersistedMeeting(uuid4(), True)
        self.records[session_id] = record
        return record

    async def store_artifact(self, meeting_id, session_id, artifact):
        self.calls.append(("ready", session_id, meeting_id, artifact))

    async def mark_artifact_failed(self, meeting_id, session_id):
        self.calls.append(("failed", session_id, meeting_id))


class RecordingProvider:
    def __init__(self, *, fail=False) -> None:
        self.calls = 0
        self.fail = fail

    async def generate(self, _request):
        self.calls += 1
        if self.fail:
            raise RuntimeError("provider unavailable")
        return MeetingArtifact(summary="A recorded meeting")


async def test_only_final_explicit_stop_persists_once_before_artifact() -> None:
    history = RecordingHistory()
    provider = RecordingProvider()
    registry = MeetingSessionRegistry(object(), history=history, artifact_provider=provider)
    session_id = str(uuid4())
    first, second = object(), object()
    events: list[dict] = []

    async def emit(event):
        events.append(event)

    registry.activate(session_id, "microphone", first, emit)
    registry.activate(session_id, "system", second, emit)
    registry.add_utterance(
        session_id, "microphone", "We decided to use Redis for the worker queue."
    )
    registry.add_utterance(session_id, "system", "Alex will update the worker config by Friday.")
    assert not await registry.deactivate(session_id, "microphone", first, finalize=True)
    assert history.calls == []
    assert await registry.deactivate(session_id, "system", second, finalize=True)
    assert [call[0] for call in history.calls] == ["finalize", "ready"]
    assert [item.text for item in history.calls[0][2]] == [
        "We decided to use Redis for the worker queue.",
        "Alex will update the worker config by Friday.",
    ]
    assert [event["type"] for event in events] == [
        "meeting.artifact.started",
        "meeting.artifact.updated",
    ]
    assert provider.calls == 1
    assert not await registry.deactivate(session_id, "system", second, finalize=True)
    assert len(history.calls) == 2


async def test_disconnect_does_not_persist_and_provider_failure_does() -> None:
    history = RecordingHistory()
    provider = RecordingProvider(fail=True)
    registry = MeetingSessionRegistry(object(), history=history, artifact_provider=provider)
    disconnected = str(uuid4())
    connection = object()

    async def emit(_event):
        return None

    registry.activate(disconnected, "system", connection, emit)
    registry.add_utterance(disconnected, "system", "There is a decision about Redis today.")
    await registry.deactivate(disconnected, "system", connection)
    assert history.calls == []

    failed = str(uuid4())
    failed_connection = object()
    registry.activate(failed, "system", failed_connection, emit)
    registry.add_utterance(failed, "system", "We decided to use Redis for the worker queue.")
    registry.add_utterance(failed, "system", "Alex will update the worker config by Friday.")
    await registry.deactivate(failed, "system", failed_connection, finalize=True)
    assert [call[0] for call in history.calls] == ["finalize", "failed"]
    assert history.calls[1][1] == failed


async def test_short_meeting_is_persisted_without_artifact() -> None:
    history = RecordingHistory()
    provider = RecordingProvider()
    registry = MeetingSessionRegistry(object(), history=history, artifact_provider=provider)
    session_id = str(uuid4())
    connection = object()

    async def emit(_event):
        return None

    registry.activate(session_id, "microphone", connection, emit)
    registry.add_utterance(session_id, "microphone", "Okay thanks.")
    await registry.deactivate(session_id, "microphone", connection, finalize=True)
    assert history.calls[0][3] is False
    assert provider.calls == 0


async def test_quality_rejection_never_enters_persisted_raw_transcript(monkeypatch) -> None:
    from meeting_copilot_backend import main

    history = RecordingHistory()
    registry = MeetingSessionRegistry(
        object(), history=history, artifact_provider=RecordingProvider()
    )
    session_id = str(uuid4())
    connection = object()

    async def emit(_event):
        return None

    registry.activate(session_id, "microphone", connection, emit)
    results = [
        TranscriptResult(
            source="microphone",
            text=text,
            language="en",
            duration_ms=1000,
            transcription_ms=10,
            realtime_factor=0.01,
            diagnostics=None,
        )
        for text in (
            "Keep validation in Python for the backend.",
            "Okay. Okay. Okay. Thank you. Okay.",
        )
    ]

    async def transcribe(_segment):
        return results.pop(0)

    class FakeWebSocket:
        async def send_json(self, _event):
            return None

    class FakeRetriever:
        def add(self, _result):
            return None

    monkeypatch.setattr(main, "transcription_service", SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(main, "meeting_sessions", registry)
    websocket = FakeWebSocket()
    segment = CompletedSpeechSegment("microphone", (bytes(640),), 1000)
    await main.emit_transcript(websocket, segment, FakeRetriever(), session_id)
    await main.emit_transcript(websocket, segment, FakeRetriever(), session_id)
    await registry.deactivate(session_id, "microphone", connection, finalize=True)
    assert [item.text for item in history.calls[0][2]] == [
        "Keep validation in Python for the backend."
    ]
