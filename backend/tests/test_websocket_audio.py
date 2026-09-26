import struct
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from meeting_copilot_backend.main import app

AUDIO_FORMAT = {"sample_rate": 16_000, "channels": 1, "sample_format": "s16le"}


def start_stream(websocket: object, source: str) -> None:
    websocket.send_json(
        {
            "type": "audio.start",
            "meeting_session_id": "test-meeting",
            "source": source,
            "format": AUDIO_FORMAT,
        }
    )
    assert websocket.receive_json() == {
        "type": "audio.status",
        "source": source,
        "status": "streaming",
    }


def test_websocket_accepts_binary_pcm_and_returns_a_source_level() -> None:
    client = TestClient(app)

    with client.websocket_connect("/ws") as websocket:
        start_stream(websocket, "system")
        websocket.send_bytes(struct.pack("<h", 8_000) * 320)
        response = websocket.receive_json()

    assert response["type"] == "audio.level"
    assert response["source"] == "system"
    assert response["level"] > 0


def test_system_and_microphone_streams_keep_independent_levels() -> None:
    client = TestClient(app)

    with client.websocket_connect("/ws") as system_socket:
        with client.websocket_connect("/ws") as microphone_socket:
            start_stream(system_socket, "system")
            start_stream(microphone_socket, "microphone")
            system_socket.send_bytes(bytes(640))
            microphone_socket.send_bytes(struct.pack("<h", 8_000) * 320)
            system_level = system_socket.receive_json()
            microphone_level = microphone_socket.receive_json()

    assert system_level == {"type": "audio.level", "source": "system", "level": 0.0}
    assert microphone_level["type"] == "audio.level"
    assert microphone_level["source"] == "microphone"
    assert microphone_level["level"] > 0


@pytest.mark.parametrize("skill_count", [0, 1, 3])
def test_audio_start_resolves_valid_active_skill_ids_once(
    monkeypatch: pytest.MonkeyPatch, skill_count: int
) -> None:
    from meeting_copilot_backend import main
    from meeting_copilot_backend.skills import ActiveSkill

    selected = [str(uuid4()) for _ in range(skill_count)]
    calls: list[list[str]] = []

    async def resolve(ids: list[str], _session: object) -> tuple[ActiveSkill, ...]:
        calls.append(ids)
        return tuple(
            ActiveSkill(
                id=item,
                name=f"Skill {index}",
                description=None,
                version=None,
                instructions="Use this as lower-priority guidance.",
            )
            for index, item in enumerate(ids)
        )

    monkeypatch.setattr(main, "resolve_skills", resolve)
    client = TestClient(main.app)

    with client.websocket_connect("/ws") as websocket:
        websocket.send_json(
            {
                "type": "audio.start",
                "meeting_session_id": str(uuid4()),
                "source": "microphone",
                "format": AUDIO_FORMAT,
                "active_skill_ids": selected,
            }
        )
        assert websocket.receive_json()["status"] == "streaming"

    assert calls == [selected]


@pytest.mark.parametrize(
    ("active_skill_ids", "message"),
    [
        ([str(uuid4()) for _ in range(4)], "At most 3"),
        ([str(uuid4())] * 2, "duplicates"),
        (["not-a-uuid"], "valid UUID"),
    ],
)
def test_audio_start_rejects_invalid_active_skill_ids(
    active_skill_ids: list[str], message: str
) -> None:
    client = TestClient(app)

    with client.websocket_connect("/ws") as websocket:
        websocket.send_json(
            {
                "type": "audio.start",
                "meeting_session_id": str(uuid4()),
                "source": "microphone",
                "format": AUDIO_FORMAT,
                "active_skill_ids": active_skill_ids,
            }
        )
        error = websocket.receive_json()

    assert error["type"] == "audio.error"
    assert message.casefold() in error["message"].casefold()


def test_audio_start_reports_unknown_active_skill_without_starting_a_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main

    async def resolve(_ids: list[str], _session: object):
        raise ValueError("One or more active Skills no longer exist.")

    monkeypatch.setattr(main, "resolve_skills", resolve)
    client = TestClient(main.app)

    session_id = str(uuid4())
    with client.websocket_connect("/ws") as websocket:
        websocket.send_json(
            {
                "type": "audio.start",
                "meeting_session_id": session_id,
                "source": "microphone",
                "format": AUDIO_FORMAT,
                "active_skill_ids": [str(uuid4())],
            }
        )
        error = websocket.receive_json()

    assert error == {
        "type": "audio.error",
        "message": "One or more active Skills no longer exist.",
    }
    assert session_id not in main.meeting_sessions._sessions
