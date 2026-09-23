"""Local, session-only transcription of completed VAD segments."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy

from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment


@dataclass(frozen=True)
class TranscriptionConfig:
    """v1 configuration; set language to None with a multilingual model later."""

    model_name: str = "base.en"
    language: str | None = "en"


@dataclass(frozen=True)
class BackendTranscription:
    text: str
    language: str


@dataclass(frozen=True)
class TranscriptResult:
    source: str
    text: str
    language: str
    duration_ms: int
    transcription_ms: int
    realtime_factor: float


class TranscriptionBackend(Protocol):
    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription: ...


class FasterWhisperBackend:
    """Lazily loads one configured CPU INT8 faster-whisper model for the process."""

    def __init__(self, config: TranscriptionConfig = TranscriptionConfig()) -> None:
        self._config = config
        self._model: object | None = None

    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self._config.model_name, device="cpu", compute_type="int8")
        audio = numpy.frombuffer(b"".join(segment.frames), dtype=numpy.int16).astype(numpy.float32)
        audio /= 32_768.0
        segments, info = self._model.transcribe(
            audio,
            beam_size=1,
            language=self._config.language,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(item.text.strip() for item in segments).strip()
        return BackendTranscription(text=text, language=info.language or "und")


class TranscriptionService:
    """Runs blocking model inference off the event loop and retains no transcript history."""

    def __init__(self, backend: TranscriptionBackend) -> None:
        self._backend = backend
        self._lock = asyncio.Lock()

    async def transcribe(self, segment: CompletedSpeechSegment) -> TranscriptResult | None:
        if not segment.frames or segment.duration_ms <= 0:
            return None
        started_at = perf_counter()
        async with self._lock:
            transcription = await asyncio.to_thread(self._backend.transcribe, segment)
        elapsed_ms = round((perf_counter() - started_at) * 1_000)
        if not transcription.text:
            return None
        return TranscriptResult(
            source=segment.source,
            text=transcription.text,
            language=transcription.language,
            duration_ms=segment.duration_ms,
            transcription_ms=elapsed_ms,
            realtime_factor=elapsed_ms / segment.duration_ms,
        )
