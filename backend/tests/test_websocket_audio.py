import struct

from fastapi.testclient import TestClient

from meeting_copilot_backend.main import app

AUDIO_FORMAT = {"sample_rate": 16_000, "channels": 1, "sample_format": "s16le"}


def test_websocket_accepts_binary_pcm_and_returns_a_level() -> None:
    client = TestClient(app)

    with client.websocket_connect("/ws") as websocket:
        websocket.send_json({"type": "audio.start", "format": AUDIO_FORMAT})
        assert websocket.receive_json() == {"type": "audio.status", "status": "streaming"}
        websocket.send_bytes(struct.pack("<hhhh", 8_000, -8_000, 8_000, -8_000))
        response = websocket.receive_json()

    assert response["type"] == "audio.level"
    assert response["level"] > 0
