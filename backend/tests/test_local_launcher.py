from pathlib import Path


def test_local_launcher_explicitly_defaults_to_hybrid_without_hotwords() -> None:
    launcher = Path(__file__).parents[2] / "scripts" / "run-local.sh"
    contents = launcher.read_text()

    assert 'export VAD_PROVIDER="${VAD_PROVIDER:-hybrid}"' in contents
    assert "Streaming boundaries: WebRTC" in contents
    assert "Segment validation: Silero" in contents
    assert "STT_HOTWORDS" in contents
    assert "export STT_HOTWORDS=" not in contents
