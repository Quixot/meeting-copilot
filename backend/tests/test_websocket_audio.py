import struct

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
