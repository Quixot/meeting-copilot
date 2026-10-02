from __future__ import annotations

import asyncio
import wave
from datetime import UTC, datetime
from pathlib import Path

import pytest

from meeting_copilot_backend import transcription
from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.stt_debug import (
    SttDebugCapture,
    debug_capture_from_environment,
    load_captured_segment,
    replay_segment,
)
from meeting_copilot_backend.transcription import (
    BackendTranscription,
    TranscriptionConfig,
    TranscriptionDiagnostics,
    TranscriptionService,
)

PCM = bytes(range(256)) * 5


def completed_segment(source: str = "microphone") -> CompletedSpeechSegment:
    return CompletedSpeechSegment(source, (PCM[:640], PCM[640:]), 40)


def test_capture_is_disabled_without_a_directory(tmp_path: Path) -> None:
    class Backend:
        def transcribe(self, _segment: CompletedSpeechSegment) -> BackendTranscription:
            return BackendTranscription("No artifact", "en")

    assert debug_capture_from_environment({}) is None
    assert debug_capture_from_environment({"STT_DEBUG_CAPTURE_DIR": "   "}) is None
    assert asyncio.run(TranscriptionService(Backend()).transcribe(completed_segment())) is not None
    assert list(tmp_path.iterdir()) == []


def test_capture_writes_exact_pcm_wav_with_debuggable_source_filename(tmp_path: Path) -> None:
    capture = SttDebugCapture(
        tmp_path,
        clock=lambda: datetime(2026, 10, 1, 17, 44, 55, 123_000, tzinfo=UTC),
    )
    segment = completed_segment("system")

    output = capture.capture(segment)

    assert output.name == "20261001T174455.123Z_system_000001.wav"
    assert "transcript" not in output.name
    with wave.open(str(output), "rb") as audio_file:
        assert audio_file.getnchannels() == 1
        assert audio_file.getsampwidth() == 2
        assert audio_file.getframerate() == 16_000
        assert audio_file.readframes(audio_file.getnframes()) == b"".join(segment.frames)


def test_capture_directory_can_be_configured_from_environment(tmp_path: Path) -> None:
    capture = debug_capture_from_environment({"STT_DEBUG_CAPTURE_DIR": str(tmp_path)})

    assert capture is not None
    assert capture.capture(completed_segment()).parent == tmp_path


def test_capture_failure_logs_warning_and_transcription_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingCapture:
        def capture(self, _segment: CompletedSpeechSegment) -> None:
            raise OSError("disk full")

    class Backend:
        def transcribe(self, _segment: CompletedSpeechSegment) -> BackendTranscription:
            return BackendTranscription("Still transcribed", "en")

    service = TranscriptionService(Backend(), debug_capture=FailingCapture())
    warning_messages: list[str] = []
    monkeypatch.setattr(
        transcription.logger,
        "warning",
        lambda message, *_args, **_kwargs: warning_messages.append(message),
    )

    result = asyncio.run(service.transcribe(completed_segment()))

    assert result is not None
    assert result.text == "Still transcribed"
    assert warning_messages == ["STT debug capture failed for %s; continuing transcription."]


@pytest.mark.parametrize(
    ("channels", "sample_width", "sample_rate", "message"),
    [
        (2, 2, 16_000, "expected mono"),
        (1, 1, 16_000, "expected signed 16-bit"),
        (1, 2, 44_100, "expected 16000 Hz"),
    ],
)
def test_replay_rejects_wav_with_an_unexpected_format(
    tmp_path: Path,
    channels: int,
    sample_width: int,
    sample_rate: int,
    message: str,
) -> None:
    path = tmp_path / "malformed.wav"
    with wave.open(str(path), "wb") as audio_file:
        audio_file.setnchannels(channels)
        audio_file.setsampwidth(sample_width)
        audio_file.setframerate(sample_rate)
        audio_file.writeframes(bytes(640))

    with pytest.raises(ValueError, match=message):
        load_captured_segment(path)


def test_replay_uses_selected_production_configuration_without_loading_whisper(
    tmp_path: Path,
) -> None:
    path = SttDebugCapture(tmp_path).capture(completed_segment())
    observed_configs: list[TranscriptionConfig] = []

    class FakeBackend:
        def __init__(self, config: TranscriptionConfig, *, hotwords: str | None) -> None:
            observed_configs.append(config)
            assert hotwords is None

        def transcribe(self, _segment: CompletedSpeechSegment) -> BackendTranscription:
            return BackendTranscription(
                "Replay text",
                "en",
                TranscriptionDiagnostics(1, 0.1, -0.2, 1.3),
            )

    config = TranscriptionConfig(model_name="fixture", device="cpu", compute_type="int8")
    result = asyncio.run(replay_segment(path, config=config, backend_factory=FakeBackend))

    assert observed_configs == [config]
    assert result is not None
    assert result.text == "Replay text"
    assert result.diagnostics == TranscriptionDiagnostics(1, 0.1, -0.2, 1.3)


def test_replay_passes_experimental_hotwords_only_to_its_backend(tmp_path: Path) -> None:
    path = SttDebugCapture(tmp_path).capture(completed_segment())
    observed_hotwords: list[str | None] = []

    class FakeBackend:
        def __init__(self, _config: TranscriptionConfig, *, hotwords: str | None) -> None:
            observed_hotwords.append(hotwords)

        def transcribe(self, _segment: CompletedSpeechSegment) -> BackendTranscription:
            return BackendTranscription("Replay text", "en")

    result = asyncio.run(
        replay_segment(
            path,
            config=TranscriptionConfig(),
            hotwords="FastAPI PostgreSQL SQLite",
            backend_factory=FakeBackend,
        )
    )

    assert result is not None
    assert observed_hotwords == ["FastAPI PostgreSQL SQLite"]
