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
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 1
    vad_filter: bool = False
    condition_on_previous_text: bool = False


@dataclass(frozen=True)
class TranscriptionDiagnostics:
    """Aggregated faster-whisper segment values retained for backend diagnostics."""

    segment_count: int
    no_speech_prob: float | None
    avg_logprob: float | None
    compression_ratio: float | None


@dataclass(frozen=True)
class BackendTranscription:
    text: str
    language: str
    diagnostics: TranscriptionDiagnostics | None = None


@dataclass(frozen=True)
class TranscriptResult:
    source: str
    text: str
    language: str
    duration_ms: int
    transcription_ms: int
    realtime_factor: float
    diagnostics: TranscriptionDiagnostics | None = None


class TranscriptionBackend(Protocol):
    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription: ...


class FasterWhisperBackend:
    """Lazily loads one configured CPU INT8 faster-whisper model for the process."""

    def __init__(self, config: TranscriptionConfig = TranscriptionConfig()) -> None:
        self._config = config
        self._model: object | None = None

    def load(self) -> None:
        """Construct the configured model once; useful for isolated benchmark timing."""
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._config.model_name,
                device=self._config.device,
                compute_type=self._config.compute_type,
            )

    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription:
        self.load()
        audio = numpy.frombuffer(b"".join(segment.frames), dtype=numpy.int16).astype(numpy.float32)
        audio /= 32_768.0
        segments, info = self._model.transcribe(
            audio,
            beam_size=self._config.beam_size,
            language=self._config.language,
            vad_filter=self._config.vad_filter,
            condition_on_previous_text=self._config.condition_on_previous_text,
        )
        completed_segments = list(segments)
        text = " ".join(item.text.strip() for item in completed_segments).strip()
        return BackendTranscription(
            text=text,
            language=info.language or "und",
            diagnostics=_aggregate_diagnostics(completed_segments),
        )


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
            diagnostics=transcription.diagnostics,
        )


def _aggregate_diagnostics(segments: list[object]) -> TranscriptionDiagnostics | None:
    """Use max no-speech probability and duration-weighted text quality values."""
    if not segments:
        return None

    weighted_values: list[tuple[float, float, float]] = []
    no_speech_probabilities: list[float] = []
    for segment in segments:
        try:
            start = float(getattr(segment, "start"))
            end = float(getattr(segment, "end"))
            avg_logprob = float(getattr(segment, "avg_logprob"))
            compression_ratio = float(getattr(segment, "compression_ratio"))
            no_speech_probability = float(getattr(segment, "no_speech_prob"))
        except (AttributeError, TypeError, ValueError):
            continue
        weighted_values.append((max(end - start, 0.0), avg_logprob, compression_ratio))
        no_speech_probabilities.append(no_speech_probability)

    if not weighted_values:
        return None
    total_weight = sum(weight for weight, _, _ in weighted_values)
    if total_weight == 0:
        total_weight = float(len(weighted_values))
        weighted_values = [(1.0, avg_logprob, ratio) for _, avg_logprob, ratio in weighted_values]
    avg_logprob = sum(weight * value for weight, value, _ in weighted_values) / total_weight
    compression_ratio = sum(weight * value for weight, _, value in weighted_values) / total_weight
    return TranscriptionDiagnostics(
        segment_count=len(segments),
        no_speech_prob=max(no_speech_probabilities),
        avg_logprob=avg_logprob,
        compression_ratio=compression_ratio,
    )
