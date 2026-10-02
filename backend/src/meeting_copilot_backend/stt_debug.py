"""Optional diagnostic capture and replay for the exact live STT PCM input."""

from __future__ import annotations

import argparse
import asyncio
import itertools
import wave
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from meeting_copilot_backend.speech_segmentation import (
    SAMPLE_RATE,
    CompletedSpeechSegment,
)
from meeting_copilot_backend.transcription import (
    FasterWhisperBackend,
    TranscriptionConfig,
    TranscriptionService,
    TranscriptResult,
)

SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1


class SttDebugCapture:
    """Writes optional WAV artifacts without transforming the STT input PCM."""

    def __init__(
        self,
        directory: Path,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._directory = directory
        self._clock = clock or (lambda: datetime.now(UTC))
        self._sequence = itertools.count(1)

    def capture(self, segment: CompletedSpeechSegment) -> Path:
        """Persist exact concatenated segment frames in a standard PCM WAV file."""
        captured_at = self._clock()
        timestamp = captured_at.strftime("%Y%m%dT%H%M%S")
        milliseconds = captured_at.microsecond // 1_000
        sequence = next(self._sequence)
        filename = f"{timestamp}.{milliseconds:03d}Z_{segment.source}_{sequence:06d}.wav"
        destination = self._directory / filename
        pcm = b"".join(segment.frames)

        self._directory.mkdir(parents=True, exist_ok=True)
        with wave.open(str(destination), "wb") as audio_file:
            audio_file.setnchannels(CHANNELS)
            audio_file.setsampwidth(SAMPLE_WIDTH_BYTES)
            audio_file.setframerate(SAMPLE_RATE)
            audio_file.writeframes(pcm)
        return destination


def debug_capture_from_environment(
    environ: dict[str, str] | None = None,
) -> SttDebugCapture | None:
    """Return a capture writer only when the diagnostic directory is explicitly set."""
    import os

    environment = os.environ if environ is None else environ
    configured_directory = environment.get("STT_DEBUG_CAPTURE_DIR", "").strip()
    if not configured_directory:
        return None
    return SttDebugCapture(Path(configured_directory).expanduser())


def load_captured_segment(path: Path) -> CompletedSpeechSegment:
    """Load one uncompressed 16 kHz mono signed-16-bit WAV for isolated STT replay."""
    try:
        with wave.open(str(path), "rb") as audio_file:
            _validate_wav(audio_file, path)
            pcm = audio_file.readframes(audio_file.getnframes())
    except wave.Error as error:
        raise ValueError(f"Invalid WAV file {path}: {error}") from error

    if len(pcm) % SAMPLE_WIDTH_BYTES:
        raise ValueError(f"Invalid WAV file {path}: PCM data is not 16-bit aligned.")
    duration_ms = len(pcm) // SAMPLE_WIDTH_BYTES * 1_000 // SAMPLE_RATE
    if duration_ms <= 0:
        raise ValueError(f"Invalid WAV file {path}: audio is empty.")
    return CompletedSpeechSegment("replay", (pcm,), duration_ms)


def _validate_wav(audio_file: wave.Wave_read, path: Path) -> None:
    if audio_file.getnchannels() != CHANNELS:
        raise ValueError(f"Invalid WAV file {path}: expected mono audio.")
    if audio_file.getsampwidth() != SAMPLE_WIDTH_BYTES:
        raise ValueError(f"Invalid WAV file {path}: expected signed 16-bit PCM.")
    if audio_file.getframerate() != SAMPLE_RATE:
        raise ValueError(f"Invalid WAV file {path}: expected 16000 Hz audio.")
    if audio_file.getcomptype() != "NONE":
        raise ValueError(f"Invalid WAV file {path}: expected uncompressed PCM.")


async def replay_segment(
    path: Path,
    *,
    config: TranscriptionConfig | None = None,
    hotwords: str | None = None,
    backend_factory: Callable[..., FasterWhisperBackend] = FasterWhisperBackend,
) -> TranscriptResult | None:
    """Transcribe one captured segment using the active production STT configuration."""
    selected_config = config or TranscriptionConfig.from_environment()
    service = TranscriptionService(backend_factory(selected_config, hotwords=hotwords))
    return await service.transcribe(load_captured_segment(path))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay a captured Meeting Copilot STT WAV.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    replay_parser = subparsers.add_parser("replay", help="Transcribe one captured WAV.")
    replay_parser.add_argument("wav", type=Path, help="Captured mono 16 kHz signed-16-bit WAV")
    replay_parser.add_argument(
        "--hotwords",
        help="Experimental faster-whisper hotword string; never used by live transcription.",
    )
    arguments = parser.parse_args(argv)

    if arguments.command != "replay":
        parser.error(f"Unsupported command: {arguments.command}")
    try:
        config = TranscriptionConfig.from_environment()
        result = asyncio.run(
            replay_segment(arguments.wav, config=config, hotwords=arguments.hotwords)
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    _print_replay_result(result, config, arguments.hotwords)


def _print_replay_result(
    result: TranscriptResult | None,
    config: TranscriptionConfig,
    hotwords: str | None,
) -> None:
    print(
        "STT config: "
        f"model={config.model_name} device={config.device} compute_type={config.compute_type} "
        f"language={config.language} beam_size={config.beam_size} "
        f"vad_filter={config.vad_filter} "
        f"condition_on_previous_text={config.condition_on_previous_text}"
    )
    print(f"Hotwords: {hotwords or '<none>'}")
    if result is None:
        print("Hypothesis: <empty>")
        return
    print(f"Hypothesis: {result.text}")
    print(f"Transcription latency: {result.transcription_ms} ms")
    diagnostics = result.diagnostics
    print(f"No-speech probability: {diagnostics.no_speech_prob if diagnostics else None}")
    print(f"Average log probability: {diagnostics.avg_logprob if diagnostics else None}")
    print(f"Compression ratio: {diagnostics.compression_ratio if diagnostics else None}")
