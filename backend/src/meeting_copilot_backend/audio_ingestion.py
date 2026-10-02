import asyncio
import logging
import math
import os
import struct
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy

from meeting_copilot_backend.speech_segmentation import (
    FRAME_BYTES,
    FRAME_DURATION_MS,
    CompletedSpeechSegment,
    SegmentationResult,
    SileroSpeechSegmenter,
    SileroVADConfig,
    SpeechDetector,
    SpeechSegmenter,
    WebRtcSpeechDetector,
)

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_SAMPLE_FORMAT = "s16le"
MAX_FRAME_BYTES = 8_192
AUDIO_SOURCES = frozenset({"system", "microphone"})
VAD_PROVIDERS = frozenset({"webrtc", "hybrid", "silero"})

logger = logging.getLogger("meeting_copilot_backend.audio")


@dataclass(frozen=True)
class VADConfig:
    """Select an explicit upstream VAD provider; no automatic fallback is used."""

    provider: str = "webrtc"

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "VADConfig":
        environment = os.environ if environ is None else environ
        config = cls(provider=environment.get("VAD_PROVIDER", "webrtc").strip().casefold())
        config.validate()
        return config

    def validate(self) -> None:
        if self.provider not in VAD_PROVIDERS:
            raise ValueError("VAD_PROVIDER must be one of: webrtc, hybrid, silero.")


class SpeechSegmentValidator(Protocol):
    def contains_speech(self, segment: CompletedSpeechSegment) -> bool: ...


class SileroSegmentValidator:
    """Validate a completed WebRTC candidate without altering its PCM boundaries."""

    def __init__(
        self,
        config: SileroVADConfig = SileroVADConfig(),
        *,
        timestamp_function: Callable[[numpy.ndarray, object], list[dict[str, int]]] | None = None,
        options_factory: Callable[[SileroVADConfig], object] | None = None,
    ) -> None:
        self._config = config
        self._timestamp_function = timestamp_function
        self._options_factory = options_factory
        self._runtime_cache: (
            tuple[Callable[[numpy.ndarray, object], list[dict[str, int]]], object] | None
        ) = None

    def contains_speech(self, segment: CompletedSpeechSegment) -> bool:
        timestamps, options = self._runtime()
        pcm = b"".join(segment.frames)
        audio = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32_768.0
        try:
            return bool(timestamps(audio, options))
        except Exception as error:
            raise RuntimeError(f"Silero segment validation failed: {error}") from error

    def _runtime(self) -> tuple[Callable[[numpy.ndarray, object], list[dict[str, int]]], object]:
        if self._runtime_cache is not None:
            return self._runtime_cache
        if self._timestamp_function is not None and self._options_factory is not None:
            self._runtime_cache = self._timestamp_function, self._options_factory(self._config)
            return self._runtime_cache
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
        except ImportError as error:
            raise RuntimeError(
                "Silero VAD requires faster-whisper with its bundled VAD dependencies."
            ) from error

        options = VadOptions(
            threshold=self._config.threshold,
            min_speech_duration_ms=self._config.min_speech_duration_ms,
            min_silence_duration_ms=self._config.min_silence_duration_ms,
            speech_pad_ms=self._config.speech_pad_ms,
        )

        def timestamps(audio: numpy.ndarray, vad_options: object) -> list[dict[str, int]]:
            return get_speech_timestamps(
                audio, vad_options=vad_options, sampling_rate=TARGET_SAMPLE_RATE
            )

        self._runtime_cache = timestamps, options
        return self._runtime_cache


class StreamingSileroSpeechDetector:
    """Bounded rolling-window adapter for faster-whisper's batch-oriented Silero VAD."""

    window_ms = 1_000
    analysis_hop_ms = 100

    def __init__(
        self,
        config: SileroVADConfig = SileroVADConfig(),
        *,
        timestamp_function: Callable[[numpy.ndarray, object], list[dict[str, int]]] | None = None,
        options_factory: Callable[[SileroVADConfig], object] | None = None,
    ) -> None:
        self._config = config
        self._timestamp_function = timestamp_function
        self._options_factory = options_factory
        self._frames = deque[bytes](maxlen=self.window_ms // FRAME_DURATION_MS)
        self._frames_since_analysis = 0
        self._last_decision = False
        self._runtime_cache: (
            tuple[Callable[[numpy.ndarray, object], list[dict[str, int]]], object] | None
        ) = None

    def is_speech(self, frame: bytes) -> bool:
        if len(frame) != FRAME_BYTES:
            raise ValueError(f"Silero VAD requires {FRAME_BYTES}-byte 20 ms PCM frames.")
        self._frames.append(frame)
        self._frames_since_analysis += 1
        if self._frames_since_analysis >= self.analysis_hop_ms // FRAME_DURATION_MS:
            self._frames_since_analysis = 0
            self._last_decision = self._detect_latest_frame()
        return self._last_decision

    def _detect_latest_frame(self) -> bool:
        timestamps, options = self._runtime()
        pcm = b"".join(self._frames)
        audio = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32_768.0
        try:
            segments = timestamps(audio, options)
        except Exception as error:
            raise RuntimeError(f"Silero streaming VAD detection failed: {error}") from error
        latest_start = len(audio) - FRAME_BYTES // 2
        latest_end = len(audio)
        return any(
            int(segment["start"]) < latest_end and int(segment["end"]) > latest_start
            for segment in segments
        )

    def _runtime(self) -> tuple[Callable[[numpy.ndarray, object], list[dict[str, int]]], object]:
        if self._runtime_cache is not None:
            return self._runtime_cache
        if self._timestamp_function is not None and self._options_factory is not None:
            self._runtime_cache = self._timestamp_function, self._options_factory(self._config)
            return self._runtime_cache
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
        except ImportError as error:
            raise RuntimeError(
                "Silero VAD requires faster-whisper with its bundled VAD dependencies."
            ) from error

        options = VadOptions(
            threshold=self._config.threshold,
            min_speech_duration_ms=self._config.min_speech_duration_ms,
            min_silence_duration_ms=self._config.min_silence_duration_ms,
            speech_pad_ms=self._config.speech_pad_ms,
        )

        def timestamps(audio: numpy.ndarray, vad_options: object) -> list[dict[str, int]]:
            return get_speech_timestamps(
                audio, vad_options=vad_options, sampling_rate=TARGET_SAMPLE_RATE
            )

        self._runtime_cache = timestamps, options
        return self._runtime_cache


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int
    channels: int
    sample_format: str

    @classmethod
    def from_control_message(cls, value: object) -> "AudioFormat":
        if not isinstance(value, dict):
            raise ValueError("Audio start requires a format object.")
        sample_rate = value.get("sample_rate")
        channels = value.get("channels")
        sample_format = value.get("sample_format")
        if not isinstance(sample_rate, int) or not isinstance(channels, int):
            raise ValueError("Audio format sample rate and channels must be integers.")
        if not isinstance(sample_format, str):
            raise ValueError("Audio format sample format must be a string.")
        return cls(sample_rate, channels, sample_format)


@dataclass(frozen=True)
class AudioIngestionResult:
    level: float
    segmentation: SegmentationResult


class AudioIngestor:
    """One WebSocket session owns one independently configured source and VAD state."""

    def __init__(
        self,
        detector: SpeechDetector | None = None,
        *,
        vad_config: VADConfig = VADConfig(),
        detector_factory: Callable[[VADConfig], SpeechDetector] | None = None,
        segment_validator: SpeechSegmentValidator | None = None,
        validator_factory: Callable[[], SpeechSegmentValidator] | None = None,
    ) -> None:
        self.latest_level = 0.0
        self.source: str | None = None
        self._is_configured = False
        self._detector = detector
        self._vad_config = vad_config
        self._vad_config.validate()
        self._detector_factory = detector_factory or _create_detector
        self._segment_validator = segment_validator
        self._validator_factory = validator_factory or SileroSegmentValidator
        self._segmenter: SpeechSegmenter | SileroSpeechSegmenter | None = None

    def configure(self, source: object, format_value: object) -> None:
        if not isinstance(source, str) or source not in AUDIO_SOURCES:
            raise ValueError("Audio source must be system or microphone.")
        audio_format = AudioFormat.from_control_message(format_value)
        expected_format = AudioFormat(TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_FORMAT)
        if audio_format != expected_format:
            raise ValueError(
                "Unsupported audio format. Expected mono 16 kHz signed 16-bit little-endian PCM."
            )
        self.latest_level = 0.0
        self.source = source
        detector = self._detector or self._detector_factory(self._vad_config)
        if self._vad_config.provider == "silero":
            self._segmenter = SileroSpeechSegmenter(source, detector)
        else:
            self._segmenter = SpeechSegmenter(source, detector)
        if self._vad_config.provider == "hybrid" and self._segment_validator is None:
            self._segment_validator = self._validator_factory()
        self._is_configured = True

    def ingest(self, frame: bytes) -> AudioIngestionResult:
        if not self._is_configured:
            raise ValueError("Audio frames require an audio.start control message first.")
        if not frame:
            raise ValueError("Audio frame must not be empty.")
        if len(frame) > MAX_FRAME_BYTES:
            raise ValueError("Audio frame exceeds the maximum size.")
        if len(frame) % 2 != 0:
            raise ValueError("Audio frame must contain complete 16-bit samples.")
        if len(frame) != FRAME_BYTES:
            raise ValueError("Audio frames must contain exactly one 20 ms PCM frame.")
        sample_count = len(frame) // 2
        sum_of_squares = sum(sample * sample for (sample,) in struct.iter_unpack("<h", frame))
        self.latest_level = min(1.0, math.sqrt(sum_of_squares / sample_count) / 32_768)
        assert self._segmenter is not None
        return AudioIngestionResult(self.latest_level, self._segmenter.process(frame))

    async def ingest_async(self, frame: bytes) -> AudioIngestionResult:
        """Keep CPU-only rolling Silero inference off the WebSocket event loop."""
        if self._vad_config.provider == "silero" and self._detector is None:
            return await asyncio.to_thread(self.ingest, frame)
        return self.ingest(frame)

    async def validate_segment_async(self, segment: CompletedSpeechSegment) -> bool:
        """Run hybrid Silero validation without changing the accepted PCM segment."""
        if self._vad_config.provider != "hybrid":
            return True
        assert self._segment_validator is not None
        started = perf_counter()
        accepted = await asyncio.to_thread(self._segment_validator.contains_speech, segment)
        logger.info(
            "VAD hybrid validation source=%s audio_ms=%s wall_ms=%s accepted=%s",
            segment.source,
            segment.duration_ms,
            round((perf_counter() - started) * 1_000),
            accepted,
        )
        return accepted

    def finalize(self) -> SegmentationResult:
        """Flush an active segment before resetting this source's audio state."""
        if self._segmenter is None:
            return SegmentationResult()
        return self._segmenter.finalize()

    def stop(self) -> SegmentationResult:
        result = self.finalize()
        self.latest_level = 0.0
        self.source = None
        self._is_configured = False
        if self._segmenter is not None:
            self._segmenter.reset()
        self._segmenter = None
        return result


def _create_detector(config: VADConfig) -> SpeechDetector:
    if config.provider in {"webrtc", "hybrid"}:
        return WebRtcSpeechDetector()
    if config.provider == "silero":
        return StreamingSileroSpeechDetector()
    raise ValueError(f"Unsupported VAD provider: {config.provider}")
