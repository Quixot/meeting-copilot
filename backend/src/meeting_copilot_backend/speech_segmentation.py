"""Source-isolated VAD segmentation for the fixed PCM transport format."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import webrtcvad

FRAME_DURATION_MS = 20
SAMPLE_RATE = 16_000
FRAME_BYTES = SAMPLE_RATE * FRAME_DURATION_MS // 1_000 * 2

logger = logging.getLogger("meeting_copilot_backend.audio")


class SpeechDetector(Protocol):
    def is_speech(self, frame: bytes) -> bool: ...


class WebRtcSpeechDetector:
    """WebRTC VAD for 16 kHz, mono, signed-16-bit, 20 ms PCM."""

    def __init__(self, aggressiveness: int = 3) -> None:
        self._vad = webrtcvad.Vad(aggressiveness)

    def is_speech(self, frame: bytes) -> bool:
        if len(frame) != FRAME_BYTES:
            raise ValueError(f"VAD requires {FRAME_BYTES}-byte 20 ms PCM frames.")
        return self._vad.is_speech(frame, SAMPLE_RATE)


@dataclass(frozen=True)
class SegmentationSettings:
    """Mode 3 VAD with consecutive-frame confirmation and silence hangover."""

    pre_roll_ms: int = 200
    min_speech_ms: int = 160
    min_silence_ms: int = 300

    def __post_init__(self) -> None:
        if any(value <= 0 or value % FRAME_DURATION_MS for value in self.__dict__.values()):
            raise ValueError("Segmentation timings must be positive multiples of 20 ms.")


@dataclass(frozen=True)
class SileroVADConfig:
    """The explicit Silero settings evaluated by the offline VAD benchmark."""

    threshold: float = 0.5
    min_speech_duration_ms: int = 160
    min_silence_duration_ms: int = 300
    speech_pad_ms: int = 100


@dataclass(frozen=True)
class SpeechEvent:
    type: str
    source: str
    duration_ms: int | None = None


@dataclass(frozen=True)
class CompletedSpeechSegment:
    """Transient in-memory data for a future transcription consumer."""

    source: str
    frames: tuple[bytes, ...]
    duration_ms: int


@dataclass(frozen=True)
class SegmentationResult:
    events: tuple[SpeechEvent, ...] = ()
    completed_segment: CompletedSpeechSegment | None = None


class SpeechSegmenter:
    """Turns one source's VAD decisions into stable start/end events."""

    def __init__(
        self,
        source: str,
        detector: SpeechDetector,
        settings: SegmentationSettings = SegmentationSettings(),
    ) -> None:
        self._source, self._detector, self._settings = source, detector, settings
        self._pre_roll = deque[bytes](maxlen=settings.pre_roll_ms // FRAME_DURATION_MS)
        self._candidate_frames = 0
        self._segment_frames: list[bytes] = []
        self._speech_started_frame: int | None = None
        self._last_speech_frame: int | None = None
        self._silence_frames = 0
        self._frame_number = 0

    @property
    def is_speaking(self) -> bool:
        return self._speech_started_frame is not None

    def process(self, frame: bytes) -> SegmentationResult:
        self._frame_number += 1
        voiced = self._detector.is_speech(frame)
        self._pre_roll.append(frame)
        if not self.is_speaking:
            if not voiced:
                self._candidate_frames = 0
                return SegmentationResult()
            self._candidate_frames += 1
            if self._candidate_frames < self._settings.min_speech_ms // FRAME_DURATION_MS:
                return SegmentationResult()
            self._speech_started_frame = self._frame_number - self._candidate_frames + 1
            self._last_speech_frame = self._frame_number
            self._segment_frames = list(self._pre_roll)
            self._candidate_frames = 0
            return SegmentationResult((SpeechEvent("speech.started", self._source),))

        self._segment_frames.append(frame)
        if voiced:
            self._last_speech_frame, self._silence_frames = self._frame_number, 0
            return SegmentationResult()
        self._silence_frames += 1
        if self._silence_frames < self._settings.min_silence_ms // FRAME_DURATION_MS:
            return SegmentationResult()
        assert self._speech_started_frame is not None and self._last_speech_frame is not None
        duration_ms = (self._last_speech_frame - self._speech_started_frame + 1) * FRAME_DURATION_MS
        segment = CompletedSpeechSegment(self._source, tuple(self._segment_frames), duration_ms)
        self._segment_frames = []
        self._speech_started_frame = self._last_speech_frame = None
        self._silence_frames = 0
        return SegmentationResult(
            (SpeechEvent("speech.ended", self._source, duration_ms),), segment
        )

    def reset(self) -> None:
        self._pre_roll.clear()
        self._candidate_frames = self._silence_frames = self._frame_number = 0
        self._segment_frames.clear()
        self._speech_started_frame = self._last_speech_frame = None

    def finalize(self) -> SegmentationResult:
        """Flush an active segment at end-of-stream without changing live processing."""
        if not self.is_speaking:
            return SegmentationResult()
        assert self._speech_started_frame is not None and self._last_speech_frame is not None
        duration_ms = (self._last_speech_frame - self._speech_started_frame + 1) * FRAME_DURATION_MS
        segment = CompletedSpeechSegment(self._source, tuple(self._segment_frames), duration_ms)
        self._segment_frames = []
        self._speech_started_frame = self._last_speech_frame = None
        self._silence_frames = 0
        return SegmentationResult(
            (SpeechEvent("speech.ended", self._source, duration_ms),), segment
        )


class SileroSpeechSegmenter:
    """Create segments from Silero decisions without a second VAD timing layer.

    Silero's batch adapter can report a positive decision only after several
    input frames have arrived. The raw pre-roll therefore stores original PCM,
    rather than frames that Silero has already classified as speech.
    """

    def __init__(
        self,
        source: str,
        detector: SpeechDetector,
        settings: SegmentationSettings = SegmentationSettings(),
    ) -> None:
        self._source, self._detector = source, detector
        self._pre_roll = deque[bytes](maxlen=settings.pre_roll_ms // FRAME_DURATION_MS)
        self._segment_frames: list[bytes] = []
        self._speech_started_frame: int | None = None
        self._last_speech_frame: int | None = None
        self._frame_number = 0

    @property
    def is_speaking(self) -> bool:
        return self._speech_started_frame is not None

    def process(self, frame: bytes) -> SegmentationResult:
        self._frame_number += 1
        voiced = self._detector.is_speech(frame)
        self._pre_roll.append(frame)
        if not self.is_speaking:
            if not voiced:
                return SegmentationResult()
            self._speech_started_frame = self._last_speech_frame = self._frame_number
            self._segment_frames = list(self._pre_roll)
            logger.debug("VAD=silero speech started source=%s", self._source)
            return SegmentationResult((SpeechEvent("speech.started", self._source),))

        self._segment_frames.append(frame)
        if voiced:
            self._last_speech_frame = self._frame_number
            return SegmentationResult()
        return self._complete()

    def finalize(self) -> SegmentationResult:
        """Flush active Silero speech when a source ends."""
        if not self.is_speaking:
            return SegmentationResult()
        return self._complete()

    def reset(self) -> None:
        self._pre_roll.clear()
        self._segment_frames.clear()
        self._speech_started_frame = self._last_speech_frame = None
        self._frame_number = 0

    def _complete(self) -> SegmentationResult:
        assert self._speech_started_frame is not None and self._last_speech_frame is not None
        duration_ms = (self._last_speech_frame - self._speech_started_frame + 1) * FRAME_DURATION_MS
        segment = CompletedSpeechSegment(self._source, tuple(self._segment_frames), duration_ms)
        self._segment_frames = []
        self._speech_started_frame = self._last_speech_frame = None
        logger.debug(
            "VAD=silero speech ended source=%s segment_duration_ms=%s",
            self._source,
            duration_ms,
        )
        return SegmentationResult(
            (SpeechEvent("speech.ended", self._source, duration_ms),), segment
        )
