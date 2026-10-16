"""Deterministic post-meeting artifact contract and final-source tests."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from meeting_copilot_backend.meeting_artifact_provider import (
    PROVIDER_JSON_SCHEMA,
    SYSTEM_PROMPT,
    ArtifactProviderConfig,
    FakeMeetingArtifactProvider,
    GeneratedArtifact,
    OpenAICompatibleMeetingArtifactProvider,
    normalize_artifact,
)
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactConfig,
    ArtifactTextItem,
    ArtifactUtterance,
    MeetingArtifact,
    MeetingArtifactRequest,
    prepare_transcript,
)
from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


class RecordingProvider:
    def __init__(self, artifact: MeetingArtifact | None = None) -> None:
        self.requests: list[MeetingArtifactRequest] = []
        self.artifact = artifact or MeetingArtifact(summary="The team chose a plan.")

    async def generate(self, request: MeetingArtifactRequest) -> MeetingArtifact:
        self.requests.append(request)
        return self.artifact


def fixture_utterances() -> list[ArtifactUtterance]:
    return [
        ArtifactUtterance(source="microphone", text="We decided to use Redis for the queue."),
        ArtifactUtterance(source="system", text="Alex will update the worker config by Friday."),
        ArtifactUtterance(source="microphone", text="I will check the MinIO bucket settings."),
        ArtifactUtterance(source="system", text="Who will review the migration plan?"),
    ]


def test_preparation_preserves_order_channels_and_bounds_recent_utterances() -> None:
    utterances = [
        ArtifactUtterance(source="system", text="Earlier discussion about deployment. " * 5),
        *fixture_utterances(),
    ]
    prepared = prepare_transcript(utterances, ArtifactConfig(max_transcript_chars=256))

    assert prepared is not None
    assert len(prepared.text) <= 256
    assert prepared.truncated
    assert prepared.text.splitlines()[-1] == "Others: Who will review the migration plan?"
    assert prepared.text.index("Me: I will check") < prepared.text.index("Others: Who will review")
    assert prepared.accepted_utterance_count == 5


def test_preparation_bounds_one_long_utterance_without_losing_channel() -> None:
    utterances = [ArtifactUtterance(source="system", text="word " * 200)]
    prepared = prepare_transcript(utterances, ArtifactConfig(max_transcript_chars=256))

    assert prepared is not None
    assert len(prepared.text) <= 256
    assert prepared.text.startswith("Others: [earlier words omitted] ")
    assert prepared.truncated


def test_preparation_skips_empty_or_too_short_transcript() -> None:
    assert prepare_transcript([], ArtifactConfig()) is None
    assert (
        prepare_transcript(
            [ArtifactUtterance(source="microphone", text="Okay, thanks.")], ArtifactConfig()
        )
        is None
    )


def test_normalization_drops_empty_and_duplicate_items_without_inventing_owner_or_due() -> None:
    generated = GeneratedArtifact.model_validate(
        {
            "summary": "  We   agreed on  the queue. ",
            "decisions": [{"text": "Use Redis."}, {"text": " use  redis. "}, {"text": " "}],
            "action_items": [
                {"text": "Update workers.", "owner": " Alex ", "due": " Friday "},
                {"text": " Update  workers. ", "owner": "Alex", "due": "Friday"},
                {"text": "Check MinIO.", "owner": None, "due": None},
                {"text": " ", "owner": None, "due": None},
            ],
            "unresolved_questions": [{"text": "Who reviews?"}, {"text": "who reviews?"}],
        }
    )

    artifact = normalize_artifact(generated)

    assert artifact.summary == "We agreed on the queue."
    assert artifact.decisions == [ArtifactTextItem(text="Use Redis.")]
    assert artifact.action_items == [
        ArtifactActionItem(text="Update workers.", owner="Alex", due="Friday"),
        ArtifactActionItem(text="Check MinIO.", owner=None, due=None),
    ]
    assert artifact.unresolved_questions == [ArtifactTextItem(text="Who reviews?")]


def test_unstated_owner_and_due_are_removed_even_if_model_returns_them() -> None:
    generated = GeneratedArtifact(
        summary="The team discussed a task.",
        decisions=[],
        action_items=[
            {"text": "Review the plan.", "owner": "Jamie", "due": "Friday"},
            {"text": "Check the queue.", "owner": "Me", "due": None},
        ],
        unresolved_questions=[],
    )

    artifact = normalize_artifact(generated, "Me: We need to review the plan and check the queue.")

    assert [(item.owner, item.due) for item in artifact.action_items] == [
        (None, None),
        (None, None),
    ]


def test_structured_models_reject_empty_summary_extra_fields_and_oversized_lists() -> None:
    with pytest.raises(ValueError, match="summary"):
        normalize_artifact(
            GeneratedArtifact(summary=" ", decisions=[], action_items=[], unresolved_questions=[])
        )
    with pytest.raises(ValidationError):
        GeneratedArtifact.model_validate(
            {
                "summary": "Summary",
                "decisions": [],
                "action_items": [],
                "unresolved_questions": [],
                "invented": "field",
            }
        )
    with pytest.raises(ValidationError):
        GeneratedArtifact(
            summary="Summary",
            decisions=[{"text": "Decision"}] * 13,
            action_items=[],
            unresolved_questions=[],
        )


class FakeClient:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response))])


async def test_provider_uses_strict_schema_and_transcript_only() -> None:
    provider = OpenAICompatibleMeetingArtifactProvider(
        ArtifactProviderConfig(provider="openai_compatible")
    )
    client = FakeClient(
        [
            json.dumps(
                {
                    "summary": "The team chose Redis.",
                    "decisions": [{"text": "Use Redis."}],
                    "action_items": [
                        {"text": "Update workers.", "owner": "Alex", "due": "Friday"},
                        {"text": "Check MinIO.", "owner": None, "due": None},
                    ],
                    "unresolved_questions": [{"text": "Who reviews?"}],
                }
            )
        ]
    )
    provider._client = client
    request = MeetingArtifactRequest(
        session_id="meeting",
        transcript="Me: We decided to use Redis.\nOthers: Alex will update workers by Friday.",
        accepted_utterance_count=2,
        truncated=True,
    )

    artifact = await provider.generate(request)

    assert artifact.decisions[0].text == "Use Redis."
    assert artifact.action_items[0].owner == "Alex"
    assert artifact.action_items[1].owner is None
    assert artifact.action_items[1].due is None
    assert artifact.unresolved_questions[0].text == "Who reviews?"
    call = client.calls[0]
    assert call["response_format"]["json_schema"]["schema"] == PROVIDER_JSON_SCHEMA
    assert "Earlier utterances were omitted" in call["messages"][1]["content"]
    assert "Me: We decided" in call["messages"][1]["content"]
    assert "KNOWLEDGE" not in call["messages"][1]["content"]
    assert "Do not infer an action owner from who spoke" in SYSTEM_PROMPT


async def test_fake_provider_echoes_only_supplied_transcript() -> None:
    request = MeetingArtifactRequest(
        session_id="meeting",
        transcript="Me: We will discuss deployment next.",
        accepted_utterance_count=1,
        truncated=False,
    )
    artifact = await FakeMeetingArtifactProvider().generate(request)
    assert artifact.summary == request.transcript
    assert artifact.decisions == artifact.action_items == artifact.unresolved_questions == []


async def test_final_source_generates_once_and_first_source_does_not() -> None:
    provider = RecordingProvider()
    registry = MeetingSessionRegistry(object(), artifact_provider=provider)
    session_id = str(uuid4())
    first, second = object(), object()
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    registry.activate(session_id, "microphone", first, emit)
    registry.activate(session_id, "system", second, emit)
    for item in fixture_utterances():
        registry.add_utterance(session_id, item.source, item.text)

    assert await registry.deactivate(session_id, "microphone", first, finalize=True) is False
    assert provider.requests == []
    assert events == []
    assert await registry.deactivate(session_id, "system", second, finalize=True) is True
    assert len(provider.requests) == 1
    assert [event["type"] for event in events] == [
        "meeting.artifact.started",
        "meeting.artifact.updated",
    ]
    assert provider.requests[0].transcript.splitlines() == [
        f"{'Me' if item.source == 'microphone' else 'Others'}: {item.text}"
        for item in fixture_utterances()
    ]
    assert await registry.deactivate(session_id, "system", second, finalize=True) is False
    assert len(provider.requests) == 1


async def test_short_session_and_disconnect_never_call_provider() -> None:
    provider = RecordingProvider()
    registry = MeetingSessionRegistry(object(), artifact_provider=provider)
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    short_id, disconnected_id = str(uuid4()), str(uuid4())
    short_connection, disconnected_connection = object(), object()
    registry.activate(short_id, "microphone", short_connection, emit)
    registry.add_utterance(short_id, "microphone", "Okay, thanks.")
    assert await registry.deactivate(short_id, "microphone", short_connection, finalize=True)
    registry.activate(disconnected_id, "microphone", disconnected_connection, emit)
    for item in fixture_utterances():
        registry.add_utterance(disconnected_id, item.source, item.text)
    assert not await registry.deactivate(disconnected_id, "microphone", disconnected_connection)
    assert provider.requests == []
    assert events == []


async def test_provider_failure_still_removes_session_and_emits_error() -> None:
    class FailingProvider:
        async def generate(self, _request: MeetingArtifactRequest) -> MeetingArtifact:
            raise RuntimeError("provider unavailable")

    registry = MeetingSessionRegistry(object(), artifact_provider=FailingProvider())
    session_id, connection = str(uuid4()), object()
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    registry.activate(session_id, "system", connection, emit)
    for item in fixture_utterances():
        registry.add_utterance(session_id, item.source, item.text)
    assert await registry.deactivate(session_id, "system", connection, finalize=True)
    assert session_id not in registry._sessions
    assert [event["type"] for event in events] == [
        "meeting.artifact.started",
        "meeting.artifact.error",
    ]


async def test_old_session_result_cannot_reach_new_session_emitter() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    class SlowProvider:
        async def generate(self, _request: MeetingArtifactRequest) -> MeetingArtifact:
            started.set()
            await release.wait()
            return MeetingArtifact(summary="Old meeting.")

    registry = MeetingSessionRegistry(object(), artifact_provider=SlowProvider())
    old_id, new_id = str(uuid4()), str(uuid4())
    old_connection, new_connection = object(), object()
    old_events: list[dict[str, object]] = []
    new_events: list[dict[str, object]] = []

    async def emit_old(event: dict[str, object]) -> None:
        old_events.append(event)

    async def emit_new(event: dict[str, object]) -> None:
        new_events.append(event)

    registry.activate(old_id, "microphone", old_connection, emit_old)
    for item in fixture_utterances():
        registry.add_utterance(old_id, item.source, item.text)
    finishing = asyncio.create_task(
        registry.deactivate(old_id, "microphone", old_connection, finalize=True)
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    registry.activate(new_id, "microphone", new_connection, emit_new)
    release.set()
    await finishing

    assert [event["session_id"] for event in old_events] == [old_id, old_id]
    assert new_events == []
    await registry.deactivate(new_id, "microphone", new_connection)


def test_websocket_explicit_stop_delivers_artifact_before_stop_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main

    provider = RecordingProvider()
    registry = MeetingSessionRegistry(object(), artifact_provider=provider)
    monkeypatch.setattr(main, "meeting_sessions", registry)

    async def no_skills(_ids: list[str], _session: object) -> tuple[()]:
        return ()

    monkeypatch.setattr(main, "resolve_skills", no_skills)
    session_id = str(uuid4())

    def start(source: str) -> dict[str, object]:
        return {
            "type": "audio.start",
            "meeting_session_id": session_id,
            "active_skill_ids": [],
            "source": source,
            "format": {"sample_rate": 16_000, "channels": 1, "sample_format": "s16le"},
        }

    with TestClient(main.app) as client:
        with client.websocket_connect("/ws") as microphone:
            with client.websocket_connect("/ws") as system:
                microphone.send_json(start("microphone"))
                system.send_json(start("system"))
                assert microphone.receive_json()["status"] == "streaming"
                assert system.receive_json()["status"] == "streaming"
                for item in fixture_utterances():
                    registry.add_utterance(session_id, item.source, item.text)
                microphone.send_json({"type": "audio.stop"})
                assert microphone.receive_json()["status"] == "not-streaming"
                assert microphone.receive_json() == {
                    "type": "audio.stop.completed",
                    "session_id": session_id,
                    "meeting_completed": False,
                }
                assert provider.requests == []
                system.send_json({"type": "audio.stop"})
                assert system.receive_json()["status"] == "not-streaming"
                assert system.receive_json() == {
                    "type": "meeting.artifact.started",
                    "session_id": session_id,
                }
                updated = system.receive_json()
                assert updated["type"] == "meeting.artifact.updated"
                assert updated["artifact"]["summary"] == "The team chose a plan."
                assert system.receive_json() == {
                    "type": "audio.stop.completed",
                    "session_id": session_id,
                    "meeting_completed": True,
                }
                system.send_json({"type": "audio.stop"})
                assert system.receive_json()["status"] == "not-streaming"
                assert system.receive_json()["meeting_completed"] is False
    assert len(provider.requests) == 1


def test_final_stop_waits_for_pending_accepted_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main

    provider = RecordingProvider()
    registry = MeetingSessionRegistry(object(), artifact_provider=provider)
    monkeypatch.setattr(main, "meeting_sessions", registry)

    async def no_skills(_ids: list[str], _session: object) -> tuple[()]:
        return ()

    monkeypatch.setattr(main, "resolve_skills", no_skills)

    class FakeIngestor:
        def __init__(self, **_kwargs: object) -> None:
            self.source = "microphone"

        def configure(self, source: str, _format: object) -> None:
            self.source = source

        def finalize(self) -> SimpleNamespace:
            return SimpleNamespace(completed_segment=object())

        def stop(self) -> None:
            pass

    monkeypatch.setattr(main, "AudioIngestor", FakeIngestor)

    async def create_late_transcript(
        _websocket: object,
        _ingestor: object,
        _segment: object,
        _retriever: object,
        session_id: str,
    ) -> asyncio.Task[None]:
        async def accept() -> None:
            await asyncio.sleep(0.01)
            registry.add_utterance(
                session_id,
                "microphone",
                "We decided to use Redis. Alex will update the Celery settings by Friday.",
            )

        return asyncio.create_task(accept())

    monkeypatch.setattr(main, "create_transcript_task", create_late_transcript)
    session_id = str(uuid4())
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.send_json(
                {
                    "type": "audio.start",
                    "meeting_session_id": session_id,
                    "active_skill_ids": [],
                    "source": "microphone",
                    "format": {"sample_rate": 16_000, "channels": 1, "sample_format": "s16le"},
                }
            )
            assert websocket.receive_json()["status"] == "streaming"
            websocket.send_json({"type": "audio.stop"})
            assert websocket.receive_json()["status"] == "not-streaming"
            assert websocket.receive_json()["type"] == "meeting.artifact.started"
            assert websocket.receive_json()["type"] == "meeting.artifact.updated"
            assert websocket.receive_json()["type"] == "audio.stop.completed"
    assert len(provider.requests) == 1
    assert "Redis" in provider.requests[0].transcript
