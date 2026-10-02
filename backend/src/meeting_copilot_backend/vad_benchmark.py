"""Offline VAD comparison using the production WebRTC state machine and Silero VAD."""

from __future__ import annotations

import json
import statistics
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol, Sequence

import numpy

from meeting_copilot_backend.speech_segmentation import (
    FRAME_BYTES,
    SAMPLE_RATE,
    SegmentationSettings,
    SileroVADConfig,
    SpeechSegmenter,
    WebRtcSpeechDetector,
)
from meeting_copilot_backend.stt_benchmark import BenchmarkCorpus, BenchmarkSample, load_corpus


@dataclass(frozen=True)
class VADSegment:
    start_sample: int
    end_sample: int

    @property
    def duration_seconds(self) -> float:
        return (self.end_sample - self.start_sample) / SAMPLE_RATE


@dataclass(frozen=True)
class VADResult:
    segments: tuple[VADSegment, ...]
    audio_duration_seconds: float
    processing_ms: int

    @property
    def detected_speech(self) -> bool:
        return bool(self.segments)

    @property
    def total_speech_seconds(self) -> float:
        return sum(segment.duration_seconds for segment in self.segments)

    @property
    def speech_ratio(self) -> float:
        if self.audio_duration_seconds == 0:
            return 0.0
        return self.total_speech_seconds / self.audio_duration_seconds


class VADDetector(Protocol):
    name: str

    def detect(self, pcm: bytes) -> VADResult: ...

    def configuration(self) -> dict[str, object]: ...


class WebRtcBenchmarkDetector:
    """Feeds PCM through the same WebRTC detector and segmenter used in production."""

    name = "webrtc"

    def __init__(
        self,
        *,
        aggressiveness: int = 3,
        settings: SegmentationSettings = SegmentationSettings(),
        detector_factory: Callable[[], object] | None = None,
    ) -> None:
        self._aggressiveness = aggressiveness
        self._settings = settings
        self._detector_factory = detector_factory or (lambda: WebRtcSpeechDetector(aggressiveness))

    def configuration(self) -> dict[str, object]:
        return {"aggressiveness": self._aggressiveness, **asdict(self._settings)}

    def detect(self, pcm: bytes) -> VADResult:
        if len(pcm) % 2:
            raise ValueError("VAD benchmark PCM must contain signed 16-bit samples.")
        total_samples = len(pcm) // 2
        started = perf_counter()
        segmenter = SpeechSegmenter("benchmark", self._detector_factory(), self._settings)
        segments: list[VADSegment] = []
        padded_pcm = pcm + bytes((-len(pcm)) % FRAME_BYTES)
        for frame_start in range(0, len(padded_pcm), FRAME_BYTES):
            result = segmenter.process(padded_pcm[frame_start : frame_start + FRAME_BYTES])
            _append_completed_segment(
                segments,
                result.completed_segment,
                min(total_samples, frame_start // 2 + FRAME_BYTES // 2),
            )
        result = segmenter.finalize()
        _append_completed_segment(segments, result.completed_segment, total_samples)
        return VADResult(
            segments=tuple(segments),
            audio_duration_seconds=total_samples / SAMPLE_RATE,
            processing_ms=round((perf_counter() - started) * 1_000),
        )


def _append_completed_segment(
    segments: list[VADSegment], object_segment: object | None, end_sample: int
) -> None:
    if object_segment is None:
        return
    frames = getattr(object_segment, "frames", ())
    frame_count = len(frames)
    if not frame_count:
        return
    start_sample = max(0, end_sample - frame_count * 320)
    segments.append(VADSegment(start_sample, end_sample))


class SileroBenchmarkDetector:
    """Lazy adapter for faster-whisper's bundled Silero ONNX VAD implementation."""

    name = "silero"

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

    def configuration(self) -> dict[str, object]:
        return {**asdict(self._config), "device": "cpu", "implementation": "faster_whisper.vad"}

    def detect(self, pcm: bytes) -> VADResult:
        if len(pcm) % 2:
            raise ValueError("VAD benchmark PCM must contain signed 16-bit samples.")
        timestamps, options = self._runtime()
        audio = numpy.frombuffer(pcm, dtype=numpy.int16).astype(numpy.float32) / 32_768.0
        started = perf_counter()
        try:
            raw_segments = timestamps(audio, options)
        except Exception as error:
            raise RuntimeError(f"Silero VAD detection failed: {error}") from error
        segments = tuple(VADSegment(int(item["start"]), int(item["end"])) for item in raw_segments)
        return VADResult(
            segments=segments,
            audio_duration_seconds=len(audio) / SAMPLE_RATE,
            processing_ms=round((perf_counter() - started) * 1_000),
        )

    def _runtime(self) -> tuple[Callable[[numpy.ndarray, object], list[dict[str, int]]], object]:
        if self._timestamp_function is not None and self._options_factory is not None:
            return self._timestamp_function, self._options_factory(self._config)
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
        except ImportError as error:
            raise RuntimeError(
                "Silero VAD requires faster-whisper with its bundled VAD dependencies."
            ) from error

        options = VadOptions(**asdict(self._config))

        def timestamps(audio: numpy.ndarray, vad_options: object) -> list[dict[str, int]]:
            return get_speech_timestamps(audio, vad_options=vad_options, sampling_rate=SAMPLE_RATE)

        return timestamps, options


class VADBenchmarkRunner:
    """Compares VAD independently from Whisper/STT and the Transcript Quality Gate."""

    def __init__(self, detectors: Sequence[VADDetector]) -> None:
        if len(detectors) < 2:
            raise ValueError("VAD comparison requires at least two detectors.")
        self._detectors = tuple(detectors)

    def run(self, corpus: BenchmarkCorpus) -> dict[str, object]:
        detector_samples = {detector.name: [] for detector in self._detectors}
        samples: list[dict[str, object]] = []
        for sample in corpus.samples:
            pcm = _read_wav_pcm(sample)
            sample_result: dict[str, object] = {
                "sample_id": sample.id,
                "category": sample.category,
                "source": sample.source,
                "expected_speech": sample.expected_speech,
            }
            for detector in self._detectors:
                result = detector.detect(pcm)
                report = _result_report(result)
                sample_result[detector.name] = report
                detector_samples[detector.name].append((sample, result))
            samples.append(sample_result)
        return {
            "benchmark_version": 1,
            "corpus": {
                "manifest": str(corpus.manifest_path),
                "sample_count": len(corpus.samples),
            },
            "detectors": {
                detector.name: {
                    "config": detector.configuration(),
                    "aggregate": aggregate_vad_metrics(detector_samples[detector.name]),
                    "categories": category_vad_metrics(detector_samples[detector.name]),
                }
                for detector in self._detectors
            },
            "samples": samples,
        }


def _result_report(result: VADResult) -> dict[str, object]:
    return {
        "detected_speech": result.detected_speech,
        "segment_count": len(result.segments),
        "total_speech_seconds": result.total_speech_seconds,
        "speech_ratio": result.speech_ratio,
        "processing_ms": result.processing_ms,
        "segments": [asdict(segment) for segment in result.segments],
    }


def _read_wav_pcm(sample: BenchmarkSample) -> bytes:
    with wave.open(str(sample.audio_path), "rb") as audio_file:
        return audio_file.readframes(audio_file.getnframes())


def aggregate_vad_metrics(
    samples: Sequence[tuple[BenchmarkSample, VADResult]],
) -> dict[str, object]:
    speech = [(sample, result) for sample, result in samples if sample.expected_speech]
    noise = [(sample, result) for sample, result in samples if not sample.expected_speech]
    true_detections = sum(result.detected_speech for _, result in speech)
    correctly_rejected = sum(not result.detected_speech for _, result in noise)
    audio_seconds = sum(result.audio_duration_seconds for _, result in samples)
    processing_seconds = sum(result.processing_ms for _, result in samples) / 1_000
    return {
        "speech_clips": len(speech),
        "noise_clips": len(noise),
        "true_speech_detections": true_detections,
        "missed_speech_clips": len(speech) - true_detections,
        "correctly_rejected_noise_clips": correctly_rejected,
        "false_positive_noise_clips": len(noise) - correctly_rejected,
        "speech_detection_recall": _rate(true_detections, len(speech)),
        "noise_rejection_rate": _rate(correctly_rejected, len(noise)),
        "false_positive_rate": _rate(len(noise) - correctly_rejected, len(noise)),
        "false_negative_rate": _rate(len(speech) - true_detections, len(speech)),
        "segment_count": sum(len(result.segments) for _, result in samples),
        "total_detected_speech_seconds": sum(result.total_speech_seconds for _, result in samples),
        "detected_speech_ratio": _rate(
            sum(result.total_speech_seconds for _, result in samples), audio_seconds
        ),
        "total_audio_seconds": audio_seconds,
        "total_processing_seconds": processing_seconds,
        "processing_rtf": _rate(processing_seconds, audio_seconds),
        "median_clip_processing_ms": statistics.median(
            [result.processing_ms for _, result in samples]
        )
        if samples
        else None,
    }


def category_vad_metrics(
    samples: Sequence[tuple[BenchmarkSample, VADResult]],
) -> dict[str, dict[str, object]]:
    categories: dict[str, list[tuple[BenchmarkSample, VADResult]]] = {}
    for sample, result in samples:
        categories.setdefault(sample.category, []).append((sample, result))
    return {
        category: aggregate_vad_metrics(items) for category, items in sorted(categories.items())
    }


def _rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def format_vad_summary(report: dict[str, object]) -> str:
    detectors = report["detectors"]
    if not isinstance(detectors, dict):
        raise ValueError("Invalid VAD benchmark report.")
    lines = [
        "VAD benchmark comparison",
        "",
        "Detector  Recall  Noise rejection  False positives  False negatives  VAD RTF",
    ]
    for name, detector in detectors.items():
        aggregate = detector["aggregate"]
        lines.append(
            f"{name:8} {_percent(aggregate['speech_detection_recall']):>7} "
            f"{_percent(aggregate['noise_rejection_rate']):>16} "
            f"{aggregate['false_positive_noise_clips']}/{aggregate['noise_clips']:<14} "
            f"{aggregate['missed_speech_clips']}/{aggregate['speech_clips']:<14} "
            f"{aggregate['processing_rtf']:.3f}"
        )
    lines.append("")
    lines.append(
        "Clip-level detection only: this corpus has no frame-level speech boundary annotations."
    )
    return "\n".join(lines)


def _percent(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def write_vad_report(report: dict[str, object], output: Path, *, overwrite: bool) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"VAD output already exists: {output}. Use --overwrite to replace it."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def run_cli(manifest: Path, output: Path | None, overwrite: bool) -> str:
    corpus = load_corpus(manifest)
    report = VADBenchmarkRunner((WebRtcBenchmarkDetector(), SileroBenchmarkDetector())).run(corpus)
    if output is not None:
        write_vad_report(report, output, overwrite=overwrite)
    return format_vad_summary(report)


def run_hard_negative_silero_check(
    speech_paths: Sequence[Path],
    noise_paths: Sequence[Path],
    *,
    detector: VADDetector | None = None,
) -> dict[str, object]:
    """Evaluate captured WebRTC-positive WAVs with only the configured Silero detector."""
    if not speech_paths or not noise_paths:
        raise ValueError("Hard-negative VAD check requires at least one speech and one noise WAV.")
    selected_detector = detector or SileroBenchmarkDetector()
    samples: list[dict[str, object]] = []
    for expected_speech, paths in ((True, speech_paths), (False, noise_paths)):
        for path in paths:
            result = selected_detector.detect(load_diagnostic_wav(path))
            samples.append(
                {
                    "path": str(path),
                    "expected_speech": expected_speech,
                    "webrtc_history": "passed",
                    "silero": _result_report(result),
                }
            )
    return {
        "diagnostic_version": 1,
        "detector": {"name": selected_detector.name, "config": selected_detector.configuration()},
        "samples": samples,
    }


def load_diagnostic_wav(path: Path) -> bytes:
    """Read an arbitrary captured WAV after validating the fixed production PCM format."""
    try:
        with wave.open(str(path), "rb") as audio_file:
            if audio_file.getnchannels() != 1:
                raise ValueError(f"Invalid diagnostic WAV {path}: expected mono audio.")
            if audio_file.getsampwidth() != 2:
                raise ValueError(f"Invalid diagnostic WAV {path}: expected signed 16-bit PCM.")
            if audio_file.getframerate() != SAMPLE_RATE:
                raise ValueError(f"Invalid diagnostic WAV {path}: expected 16000 Hz audio.")
            if audio_file.getcomptype() != "NONE":
                raise ValueError(f"Invalid diagnostic WAV {path}: expected uncompressed PCM.")
            return audio_file.readframes(audio_file.getnframes())
    except wave.Error as error:
        raise ValueError(f"Invalid diagnostic WAV {path}: {error}") from error


def format_hard_negative_silero_check(report: dict[str, object]) -> str:
    """Format per-clip Silero outcomes without implying a production decision."""
    samples = report.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Invalid hard-negative VAD report.")
    lines = ["Hard-negative Silero VAD check", ""]
    for sample in samples:
        silero = sample["silero"]
        lines.extend(
            (
                f"{sample['path']}: expected_speech={sample['expected_speech']}",
                f"  WebRTC history: {sample['webrtc_history']}",
                f"  Silero: detected_speech={silero['detected_speech']} "
                f"segment_count={silero['segment_count']} "
                f"total_speech_seconds={silero['total_speech_seconds']:.3f} "
                f"speech_ratio={silero['speech_ratio']:.3f}",
            )
        )
    return "\n".join(lines)
