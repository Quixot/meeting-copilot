"""Local, session-only transcription of completed VAD segments."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Protocol

import numpy

from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment

logger = logging.getLogger("meeting_copilot_backend.transcription")

_PROFILE_VALUES = {"cpu", "cuda", "cuda_ru"}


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
    hotwords: str | None = None

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "TranscriptionConfig":
        environment = os.environ if environ is None else environ
        profile = environment.get("STT_PROFILE", "cpu").strip().casefold()
        if profile not in _PROFILE_VALUES:
            raise ValueError("STT_PROFILE must be one of: cpu, cuda, cuda_ru.")
        profiles = {
            "cpu": cls(),
            "cuda": cls(
                model_name="distil-large-v3.5",
                device="cuda",
                compute_type="int8_float16",
            ),
            "cuda_ru": cls(
                model_name="large-v3-turbo",
                language="ru",
                device="cuda",
                compute_type="int8_float16",
            ),
        }
        base = profiles[profile]
        config = cls(
            model_name=environment.get("STT_MODEL", base.model_name),
            language=environment.get("STT_LANGUAGE", base.language or "") or None,
            device=environment.get("STT_DEVICE", base.device),
            compute_type=environment.get("STT_COMPUTE_TYPE", base.compute_type),
            beam_size=_environment_integer(environment, "STT_BEAM_SIZE", base.beam_size),
            vad_filter=_environment_flag(environment, "STT_VAD_FILTER", base.vad_filter),
            condition_on_previous_text=_environment_flag(
                environment,
                "STT_CONDITION_ON_PREVIOUS_TEXT",
                base.condition_on_previous_text,
            ),
            hotwords=environment.get("STT_HOTWORDS", "").strip() or None,
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("STT_DEVICE must be cpu or cuda.")
        if not self.model_name:
            raise ValueError("STT_MODEL must be non-empty.")
        if not self.compute_type:
            raise ValueError("STT_COMPUTE_TYPE must be non-empty.")
        if self.beam_size <= 0:
            raise ValueError("STT_BEAM_SIZE must be a positive integer.")


def _environment_flag(environment: dict[str, str], name: str, default: bool) -> bool:
    return environment.get(name, str(default)).strip().casefold() in {"1", "true", "yes", "on"}


def _environment_integer(environment: dict[str, str], name: str, default: int) -> int:
    try:
        return int(environment.get(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error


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


class TranscriptionDebugCapture(Protocol):
    def capture(self, segment: CompletedSpeechSegment) -> object: ...


class FasterWhisperBackend:
    """Lazily loads one configured CPU INT8 faster-whisper model for the process."""

    def __init__(
        self,
        config: TranscriptionConfig = TranscriptionConfig(),
        *,
        hotwords: str | None = None,
    ) -> None:
        self._config = config
        self._hotwords = hotwords if hotwords is not None else config.hotwords
        self._model: object | None = None

    def load(self) -> None:
        """Construct the configured model once; useful for isolated benchmark timing."""
        if self._model is None:
            from faster_whisper import WhisperModel

            self._validate_runtime()
            logger.info(
                "STT model loading model=%s device=%s compute_type=%s language=%s",
                self._config.model_name,
                self._config.device,
                self._config.compute_type,
                self._config.language,
            )
            started = perf_counter()
            try:
                self._model = WhisperModel(
                    self._config.model_name,
                    device=self._config.device,
                    compute_type=self._config.compute_type,
                )
            except Exception as error:
                raise RuntimeError(
                    "STT model initialization failed "
                    f"(model={self._config.model_name}, device={self._config.device}, "
                    f"compute_type={self._config.compute_type}): {error}"
                ) from error
            logger.info("STT model ready in %sms", round((perf_counter() - started) * 1_000))

    def _validate_runtime(self) -> None:
        if self._config.device != "cuda":
            return
        from meeting_copilot_backend.stt_benchmark import collect_gpu_preflight

        preflight = collect_gpu_preflight()
        if preflight.error or preflight.cuda_device_count == 0:
            raise RuntimeError(
                "CUDA STT profile is unavailable "
                f"(model={self._config.model_name}, compute_type={self._config.compute_type}): "
                f"{preflight.error or 'no CUDA devices visible to CTranslate2'}"
            )
        if self._config.compute_type not in preflight.supported_compute_types:
            raise RuntimeError(
                "CUDA STT compute type is unsupported "
                f"(compute_type={self._config.compute_type}, "
                f"supported={', '.join(preflight.supported_compute_types)})"
            )

    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription:
        self.load()
        audio = numpy.frombuffer(b"".join(segment.frames), dtype=numpy.int16).astype(numpy.float32)
        audio /= 32_768.0
        transcribe_options = {
            "beam_size": self._config.beam_size,
            "language": self._config.language,
            "vad_filter": self._config.vad_filter,
            "condition_on_previous_text": self._config.condition_on_previous_text,
        }
        if self._hotwords:
            transcribe_options["hotwords"] = self._hotwords
        segments, info = self._model.transcribe(audio, **transcribe_options)
        completed_segments = list(segments)
        text = " ".join(item.text.strip() for item in completed_segments).strip()
        return BackendTranscription(
            text=text,
            language=info.language or "und",
            diagnostics=_aggregate_diagnostics(completed_segments),
        )


class TranscriptionService:
    """Runs blocking model inference off the event loop and retains no transcript history."""

    def __init__(
        self,
        backend: TranscriptionBackend,
        *,
        debug_capture: TranscriptionDebugCapture | None = None,
    ) -> None:
        self._backend = backend
        self._debug_capture = debug_capture
        self._lock = asyncio.Lock()

    async def transcribe(
        self,
        segment: CompletedSpeechSegment,
        *,
        observe_result: Callable[[BackendTranscription, int], None] | None = None,
    ) -> TranscriptResult | None:
        if not segment.frames or segment.duration_ms <= 0:
            return None
        started_at = perf_counter()
        await self._capture_debug_segment(segment)
        async with self._lock:
            transcription = await asyncio.to_thread(self._backend.transcribe, segment)
        elapsed_ms = round((perf_counter() - started_at) * 1_000)
        if observe_result is not None:
            try:
                observe_result(transcription, elapsed_ms)
            except Exception:
                logger.warning(
                    "STT result observer failed; continuing transcription.", exc_info=True
                )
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

    async def _capture_debug_segment(self, segment: CompletedSpeechSegment) -> None:
        if self._debug_capture is None:
            return
        try:
            await asyncio.to_thread(self._debug_capture.capture, segment)
        except Exception:
            logger.warning(
                "STT debug capture failed for %s; continuing transcription.",
                segment.source,
                exc_info=True,
            )

    async def warmup(self) -> None:
        """Initialize the same shared backend/lock used by real transcription."""
        load = getattr(self._backend, "load", None)
        if load is None:
            raise RuntimeError("Configured transcription backend does not support warmup.")
        async with self._lock:
            await asyncio.to_thread(load)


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
