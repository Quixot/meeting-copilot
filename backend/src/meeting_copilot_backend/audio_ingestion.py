import math
import struct
from dataclasses import dataclass

from meeting_copilot_backend.speech_segmentation import (
    FRAME_BYTES,
    SegmentationResult,
    SpeechDetector,
    SpeechSegmenter,
    WebRtcSpeechDetector,
)

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_SAMPLE_FORMAT = "s16le"
MAX_FRAME_BYTES = 8_192
AUDIO_SOURCES = frozenset({"system", "microphone"})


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

    def __init__(self, detector: SpeechDetector | None = None) -> None:
        self.latest_level = 0.0
        self.source: str | None = None
        self._is_configured = False
        self._detector = detector
        self._segmenter: SpeechSegmenter | None = None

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
        self._segmenter = SpeechSegmenter(source, self._detector or WebRtcSpeechDetector())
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

    def stop(self) -> None:
        self.latest_level = 0.0
        self.source = None
        self._is_configured = False
        if self._segmenter is not None:
            self._segmenter.reset()
        self._segmenter = None
