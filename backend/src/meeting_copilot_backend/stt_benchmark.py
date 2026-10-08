"""Reproducible local benchmark harness for the production STT inference path."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import re
import statistics
import unicodedata
import wave
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol, Sequence

from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcript_quality import (
    TranscriptQualityDecision,
    TranscriptQualityGate,
)
from meeting_copilot_backend.transcription import (
    BackendTranscription,
    FasterWhisperBackend,
    TranscriptionConfig,
)

BENCHMARK_VERSION = 1
_REQUIRED_FIELDS = (
    "id",
    "audio",
    "category",
    "reference",
    "expected_speech",
    "expected_for_reasoning",
)
_METRIC_TOKEN_PATTERN = re.compile(r"[^\w\s]", re.UNICODE)
_TECHNICAL_TERM_PATTERN = re.compile(r"[^\w]", re.UNICODE)
_COMPARABLE_CONFIG_FIELDS = (
    "language",
    "beam_size",
    "condition_on_previous_text",
    "vad_filter",
)


@dataclass(frozen=True)
class STTBenchmarkConfig:
    """Explicit inference settings used for one comparable benchmark run."""

    model: str = TranscriptionConfig.model_name
    device: str = TranscriptionConfig.device
    compute_type: str = TranscriptionConfig.compute_type
    language: str | None = TranscriptionConfig.language
    beam_size: int = TranscriptionConfig.beam_size
    vad_filter: bool = TranscriptionConfig.vad_filter
    condition_on_previous_text: bool = TranscriptionConfig.condition_on_previous_text
    hotwords: str | None = None

    def transcription_config(self) -> TranscriptionConfig:
        return TranscriptionConfig(
            model_name=self.model,
            language=self.language,
            device=self.device,
            compute_type=self.compute_type,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
            hotwords=self.hotwords,
        )


@dataclass(frozen=True)
class BenchmarkSample:
    id: str
    audio_path: Path
    source: str
    category: str
    reference: str
    expected_speech: bool
    expected_for_reasoning: bool
    tags: tuple[str, ...] = ()
    technical_terms: tuple[str, ...] = ()
    notes: str | None = None


@dataclass(frozen=True)
class BenchmarkCorpus:
    manifest_path: Path
    root: Path
    samples: tuple[BenchmarkSample, ...]


@dataclass(frozen=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_units: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float | None:
        if self.reference_units == 0:
            return None
        return self.errors / self.reference_units


@dataclass(frozen=True)
class GPUPreflight:
    """Small CTranslate2-only runtime inspection; it never constructs a Whisper model."""

    faster_whisper_version: str | None
    ctranslate2_version: str | None
    cuda_device_count: int | None
    supported_compute_types: tuple[str, ...]
    error: str | None = None


class BenchmarkTranscriber(Protocol):
    def load(self) -> None: ...

    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription: ...


def collect_gpu_preflight(ctranslate2_module: object | None = None) -> GPUPreflight:
    """Inspect CTranslate2 without loading a model or performing inference."""
    faster_whisper_version = _distribution_version("faster-whisper")
    if ctranslate2_module is None:
        try:
            import ctranslate2
        except ImportError as error:
            return GPUPreflight(
                faster_whisper_version=faster_whisper_version,
                ctranslate2_version=None,
                cuda_device_count=None,
                supported_compute_types=(),
                error=f"CTranslate2 is unavailable: {error}",
            )
        ctranslate2_module = ctranslate2

    try:
        cuda_device_count = int(getattr(ctranslate2_module, "get_cuda_device_count")())
        supported_compute_types = tuple(
            str(value)
            for value in getattr(ctranslate2_module, "get_supported_compute_types")("cuda")
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        return GPUPreflight(
            faster_whisper_version=faster_whisper_version,
            ctranslate2_version=_module_version(ctranslate2_module),
            cuda_device_count=None,
            supported_compute_types=(),
            error=f"CTranslate2 CUDA inspection failed: {error}",
        )

    return GPUPreflight(
        faster_whisper_version=faster_whisper_version,
        ctranslate2_version=_module_version(ctranslate2_module),
        cuda_device_count=cuda_device_count,
        supported_compute_types=supported_compute_types,
        error=None,
    )


def runtime_metadata() -> dict[str, object]:
    """Return bounded runtime metadata for new reports, even without CUDA."""
    preflight = collect_gpu_preflight()
    return {
        "faster_whisper_version": preflight.faster_whisper_version,
        "ctranslate2_version": preflight.ctranslate2_version,
        "cuda_device_count": preflight.cuda_device_count,
        "supported_compute_types": list(preflight.supported_compute_types),
        "cuda_inspection_error": preflight.error,
    }


def format_gpu_preflight(preflight: GPUPreflight) -> str:
    device_count = (
        str(preflight.cuda_device_count)
        if preflight.cuda_device_count is not None
        else "unavailable"
    )
    lines = [
        "STT GPU preflight",
        f"  faster-whisper: {preflight.faster_whisper_version or 'unavailable'}",
        f"  CTranslate2: {preflight.ctranslate2_version or 'unavailable'}",
        f"  CUDA device count: {device_count}",
        "  supported CUDA compute types: "
        + (", ".join(preflight.supported_compute_types) or "unavailable"),
    ]
    if preflight.error:
        lines.append(f"  CUDA unavailable or unusable: {preflight.error}")
    elif preflight.cuda_device_count == 0:
        lines.append("  CUDA unavailable or unusable: no CUDA devices are visible to CTranslate2.")
    return "\n".join(lines)


def _distribution_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_version(module: object) -> str | None:
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else _distribution_version("ctranslate2")


def load_corpus(manifest_path: Path) -> BenchmarkCorpus:
    """Load strict JSONL entries and validate local PCM WAV input paths."""
    resolved_manifest = manifest_path.expanduser().resolve()
    if not resolved_manifest.is_file():
        raise ValueError(f"Benchmark manifest does not exist: {resolved_manifest}")
    root = resolved_manifest.parent.resolve()
    samples: list[BenchmarkSample] = []
    sample_ids: set[str] = set()

    for line_number, raw_line in enumerate(resolved_manifest.read_text().splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Manifest line {line_number}: malformed JSON.") from error
        sample = _parse_sample(value, root, line_number)
        if sample.id in sample_ids:
            raise ValueError(f"Manifest line {line_number}: duplicate sample id {sample.id!r}.")
        sample_ids.add(sample.id)
        validate_wav(sample.audio_path, sample.id)
        samples.append(sample)

    if not samples:
        raise ValueError("Benchmark manifest contains no samples.")
    return BenchmarkCorpus(resolved_manifest, root, tuple(samples))


def _parse_sample(value: object, root: Path, line_number: int) -> BenchmarkSample:
    if not isinstance(value, dict):
        raise ValueError(f"Manifest line {line_number}: each row must be a JSON object.")
    missing = [field for field in _REQUIRED_FIELDS if field not in value]
    if missing:
        raise ValueError(f"Manifest line {line_number}: missing required field {missing[0]!r}.")

    sample_id = _required_string(value["id"], "id", line_number)
    audio = _required_string(value["audio"], "audio", line_number)
    category = _required_string(value["category"], "category", line_number)
    expected_speech = _required_bool(value["expected_speech"], "expected_speech", line_number)
    reference = _required_reference(value["reference"], expected_speech, line_number)
    expected_for_reasoning = _required_bool(
        value["expected_for_reasoning"], "expected_for_reasoning", line_number
    )
    source = value.get("source", "microphone")
    if not isinstance(source, str) or not source:
        raise ValueError(f"Manifest line {line_number}: source must be a non-empty string.")
    tags = _optional_string_list(value.get("tags", []), "tags", line_number)
    technical_terms = _optional_string_list(
        value.get("technical_terms", []), "technical_terms", line_number
    )
    notes = value.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise ValueError(f"Manifest line {line_number}: notes must be a string.")

    candidate = (root / audio).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Manifest line {line_number}: audio path escapes the corpus root.")
    if not candidate.is_file():
        raise ValueError(f"Sample {sample_id!r}: audio file does not exist: {candidate}")
    if candidate.suffix.casefold() != ".wav":
        raise ValueError(f"Sample {sample_id!r}: only .wav audio is supported.")
    return BenchmarkSample(
        id=sample_id,
        audio_path=candidate,
        source=source,
        category=category,
        reference=reference,
        expected_speech=expected_speech,
        expected_for_reasoning=expected_for_reasoning,
        tags=tags,
        technical_terms=technical_terms,
        notes=notes,
    )


def _required_string(value: object, field_name: str, line_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Manifest line {line_number}: {field_name} must be a non-empty string.")
    return value


def _required_reference(value: object, expected_speech: bool, line_number: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Manifest line {line_number}: reference must be a string.")
    reference = value.strip()
    if expected_speech and not reference:
        raise ValueError(
            f"Manifest line {line_number}: reference must be non-empty "
            "when expected_speech is true."
        )
    return reference


def _required_bool(value: object, field_name: str, line_number: int) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Manifest line {line_number}: {field_name} must be a boolean.")
    return value


def _optional_string_list(value: object, field_name: str, line_number: int) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"Manifest line {line_number}: {field_name} must be an array of strings.")
    return tuple(value)


def validate_wav(audio_path: Path, sample_id: str) -> float:
    """Validate the intentionally narrow production-compatible benchmark input."""
    try:
        with wave.open(str(audio_path), "rb") as audio_file:
            channels = audio_file.getnchannels()
            sample_width = audio_file.getsampwidth()
            sample_rate = audio_file.getframerate()
            compression = audio_file.getcomptype()
            frame_count = audio_file.getnframes()
    except wave.Error as error:
        raise ValueError(f"Sample {sample_id!r}: invalid WAV file {audio_path}.") from error
    if channels != 1 or sample_width != 2 or sample_rate != 16_000 or compression != "NONE":
        raise ValueError(
            f"Sample {sample_id!r}: WAV must be mono, 16 kHz, 16-bit PCM; got "
            f"{channels} channel(s), {sample_rate} Hz, {sample_width * 8}-bit {compression}."
        )
    if frame_count <= 0:
        raise ValueError(f"Sample {sample_id!r}: WAV contains no audio frames.")
    return frame_count / sample_rate


def load_pcm_segment(sample: BenchmarkSample) -> tuple[CompletedSpeechSegment, float]:
    duration_seconds = validate_wav(sample.audio_path, sample.id)
    with wave.open(str(sample.audio_path), "rb") as audio_file:
        pcm = audio_file.readframes(audio_file.getnframes())
    return (
        CompletedSpeechSegment(
            source=sample.source,
            frames=(pcm,),
            duration_ms=round(duration_seconds * 1_000),
        ),
        duration_seconds,
    )


def normalize_metric_text(text: str) -> str:
    """NFKC/casefold, equate Russian ё/е, remove punctuation and collapse spaces."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    normalized = _METRIC_TOKEN_PATTERN.sub(" ", normalized)
    return " ".join(normalized.split())


def word_error_counts(reference: str, hypothesis: str) -> EditCounts:
    return _edit_counts(
        normalize_metric_text(reference).split(), normalize_metric_text(hypothesis).split()
    )


def character_error_counts(reference: str, hypothesis: str) -> EditCounts:
    reference_characters = list(normalize_metric_text(reference).replace(" ", ""))
    hypothesis_characters = list(normalize_metric_text(hypothesis).replace(" ", ""))
    return _edit_counts(reference_characters, hypothesis_characters)


def _edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    """Standard Levenshtein alignment with explicit S/D/I counts for aggregation."""
    rows: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(len(hypothesis) + 1)] for _ in range(len(reference) + 1)
    ]
    for index in range(1, len(reference) + 1):
        rows[index][0] = (index, 0, index, 0)
    for index in range(1, len(hypothesis) + 1):
        rows[0][index] = (index, 0, 0, index)

    for reference_index, reference_value in enumerate(reference, start=1):
        for hypothesis_index, hypothesis_value in enumerate(hypothesis, start=1):
            if reference_value == hypothesis_value:
                rows[reference_index][hypothesis_index] = rows[reference_index - 1][
                    hypothesis_index - 1
                ]
                continue
            substitution = rows[reference_index - 1][hypothesis_index - 1]
            deletion = rows[reference_index - 1][hypothesis_index]
            insertion = rows[reference_index][hypothesis_index - 1]
            candidates = (
                (substitution[0] + 1, substitution[1] + 1, substitution[2], substitution[3]),
                (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3]),
                (insertion[0] + 1, insertion[1], insertion[2], insertion[3] + 1),
            )
            rows[reference_index][hypothesis_index] = min(candidates, key=lambda item: item[0])

    _, substitutions, deletions, insertions = rows[-1][-1]
    return EditCounts(substitutions, deletions, insertions, len(reference))


def technical_term_matches(
    technical_terms: Sequence[str], hypothesis: str
) -> list[dict[str, object]]:
    compact_hypothesis = _compact_technical_text(hypothesis)
    return [
        {
            "term": term,
            "matched": _compact_technical_text(term) in compact_hypothesis,
        }
        for term in technical_terms
    ]


def _compact_technical_text(text: str) -> str:
    return _TECHNICAL_TERM_PATTERN.sub("", unicodedata.normalize("NFKC", text).casefold())


def is_noise_hallucination(hypothesis: str) -> bool:
    """Ignore whitespace/punctuation artifacts and isolated one-character fragments."""
    normalized = normalize_metric_text(hypothesis)
    tokens = normalized.split()
    return len(tokens) >= 2 or any(len(token) >= 2 for token in tokens)


class STTBenchmarkRunner:
    """Runs one explicit configuration using an isolated instance of the live wrapper."""

    def __init__(
        self,
        config: STTBenchmarkConfig,
        *,
        transcriber_factory: Callable[
            [TranscriptionConfig], BenchmarkTranscriber
        ] = FasterWhisperBackend,
        quality_gate: TranscriptQualityGate | None = None,
        runtime_metadata_provider: Callable[[], dict[str, object]] = runtime_metadata,
    ) -> None:
        self._config = config
        self._transcriber_factory = transcriber_factory
        self._quality_gate = quality_gate or TranscriptQualityGate()
        self._runtime_metadata_provider = runtime_metadata_provider

    def run(self, corpus: BenchmarkCorpus) -> dict[str, object]:
        transcriber = self._transcriber_factory(self._config.transcription_config())
        load_started = perf_counter()
        try:
            transcriber.load()
        except Exception as error:
            raise RuntimeError(
                "Benchmark model construction failed "
                f"(model={self._config.model}, device={self._config.device}, "
                f"compute_type={self._config.compute_type}): {error}"
            ) from error
        model_load_ms = _elapsed_ms(load_started)

        sample_reports: list[dict[str, object]] = []
        for sample_index, sample in enumerate(corpus.samples):
            try:
                sample_reports.append(
                    self._run_sample(transcriber, sample, first_sample=sample_index == 0)
                )
            except Exception as error:
                raise RuntimeError(f"Benchmark sample {sample.id!r} failed: {error}") from error

        aggregate = aggregate_metrics(sample_reports, model_load_ms)
        return {
            "benchmark_version": BENCHMARK_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "config": asdict(self._config),
            "runtime": self._runtime_metadata_provider(),
            "corpus": {
                "manifest": str(corpus.manifest_path),
                "sample_count": len(corpus.samples),
                "category_counts": dict(
                    sorted(Counter(sample.category for sample in corpus.samples).items())
                ),
            },
            "aggregate": aggregate,
            "category_metrics": {
                category: aggregate_metrics(
                    [sample for sample in sample_reports if sample["category"] == category],
                    model_load_ms,
                )
                for category in sorted({sample.category for sample in corpus.samples})
            },
            "samples": sample_reports,
        }

    def _run_sample(
        self,
        transcriber: BenchmarkTranscriber,
        sample: BenchmarkSample,
        *,
        first_sample: bool,
    ) -> dict[str, object]:
        segment, audio_duration_seconds = load_pcm_segment(sample)
        started = perf_counter()
        transcription = transcriber.transcribe(segment)
        transcription_ms = _elapsed_ms(started)
        quality_decision = self._quality_gate.evaluate(transcription.text)
        normalized_reference = normalize_metric_text(sample.reference)
        normalized_hypothesis = normalize_metric_text(transcription.text)
        wer = (
            word_error_counts(sample.reference, transcription.text)
            if sample.expected_speech
            else None
        )
        cer = (
            character_error_counts(sample.reference, transcription.text)
            if sample.expected_speech
            else None
        )
        technical_terms = technical_term_matches(sample.technical_terms, transcription.text)
        diagnostics = transcription.diagnostics
        return {
            "sample_id": sample.id,
            "source": sample.source,
            "category": sample.category,
            "reference": sample.reference,
            "hypothesis": transcription.text,
            "normalized_reference": normalized_reference,
            "normalized_hypothesis": normalized_hypothesis,
            "audio_duration_seconds": audio_duration_seconds,
            "model": self._config.model,
            "device": self._config.device,
            "compute_type": self._config.compute_type,
            "transcription_ms": transcription_ms,
            "rtf": transcription_ms / 1_000 / audio_duration_seconds,
            "first_transcription_ms": transcription_ms if first_sample else None,
            "no_speech_prob": diagnostics.no_speech_prob if diagnostics else None,
            "avg_logprob": diagnostics.avg_logprob if diagnostics else None,
            "compression_ratio": diagnostics.compression_ratio if diagnostics else None,
            "quality_gate": quality_decision_report(quality_decision),
            "expected_speech": sample.expected_speech,
            "expected_for_reasoning": sample.expected_for_reasoning,
            "wer": error_counts_report(wer),
            "cer": error_counts_report(cer),
            "technical_terms": technical_terms,
            "tags": list(sample.tags),
            "notes": sample.notes,
        }


def quality_decision_report(decision: TranscriptQualityDecision) -> dict[str, object]:
    diagnostics = decision.diagnostics
    return {
        "accepted_for_reasoning": decision.accepted_for_reasoning,
        "reasons": [reason.value for reason in decision.reasons],
        "diagnostics": asdict(diagnostics),
    }


def error_counts_report(counts: EditCounts | None) -> dict[str, object] | None:
    if counts is None:
        return None
    return {
        "substitutions": counts.substitutions,
        "deletions": counts.deletions,
        "insertions": counts.insertions,
        "reference_units": counts.reference_units,
        "rate": counts.rate,
    }


def aggregate_metrics(
    samples: Sequence[dict[str, object]], model_load_ms: int
) -> dict[str, object]:
    speech_samples = [sample for sample in samples if sample["expected_speech"]]
    noise_samples = [sample for sample in samples if not sample["expected_speech"]]
    word_counts = _sum_error_counts(sample["wer"] for sample in speech_samples)
    character_counts = _sum_error_counts(sample["cer"] for sample in speech_samples)
    term_matches = [
        match
        for sample in speech_samples
        for match in sample["technical_terms"]
        if isinstance(match, dict)
    ]
    matched_terms = sum(match["matched"] is True for match in term_matches)
    hallucinations = sum(
        is_noise_hallucination(str(sample["hypothesis"])) for sample in noise_samples
    )
    quality = _quality_gate_confusion(samples)
    rtfs = [float(sample["rtf"]) for sample in samples]
    transcription_seconds = sum(float(sample["transcription_ms"]) for sample in samples) / 1_000
    audio_seconds = sum(float(sample["audio_duration_seconds"]) for sample in samples)
    first_transcription_ms = int(samples[0]["transcription_ms"]) if samples else None
    return {
        "wer": word_counts.rate,
        "cer": character_counts.rate,
        "technical_term_recall": matched_terms / len(term_matches) if term_matches else None,
        "technical_terms_matched": matched_terms,
        "technical_terms_total": len(term_matches),
        "noise_hallucinations": hallucinations,
        "noise_samples": len(noise_samples),
        "hallucination_rate": hallucinations / len(noise_samples) if noise_samples else None,
        "quality_gate": quality,
        "mean_rtf": statistics.mean(rtfs) if rtfs else None,
        "median_rtf": statistics.median(rtfs) if rtfs else None,
        "p95_rtf": percentile(rtfs, 0.95),
        "total_audio_seconds": audio_seconds,
        "total_transcription_seconds": transcription_seconds,
        "model_load_ms": model_load_ms,
        "first_transcription_ms": first_transcription_ms,
        "categories": _category_counts(samples),
    }


def _sum_error_counts(reports: Sequence[object]) -> EditCounts:
    valid = [report for report in reports if isinstance(report, dict)]
    return EditCounts(
        substitutions=sum(int(report["substitutions"]) for report in valid),
        deletions=sum(int(report["deletions"]) for report in valid),
        insertions=sum(int(report["insertions"]) for report in valid),
        reference_units=sum(int(report["reference_units"]) for report in valid),
    )


def _quality_gate_confusion(samples: Sequence[dict[str, object]]) -> dict[str, object]:
    expected = [bool(sample["expected_for_reasoning"]) for sample in samples]
    actual = [
        bool(sample["quality_gate"]["accepted_for_reasoning"])
        for sample in samples
        if isinstance(sample["quality_gate"], dict)
    ]
    true_accept = sum(want and got for want, got in zip(expected, actual, strict=True))
    true_reject = sum(not want and not got for want, got in zip(expected, actual, strict=True))
    false_accept = sum(not want and got for want, got in zip(expected, actual, strict=True))
    false_reject = sum(want and not got for want, got in zip(expected, actual, strict=True))
    total = len(samples)
    return {
        "true_accept": true_accept,
        "true_reject": true_reject,
        "false_accept": false_accept,
        "false_reject": false_reject,
        "accuracy": (true_accept + true_reject) / total if total else None,
        "false_accept_rate": false_accept / total if total else None,
        "false_reject_rate": false_reject / total if total else None,
    }


def _category_counts(samples: Sequence[dict[str, object]]) -> dict[str, int]:
    return dict(sorted(Counter(str(sample["category"]) for sample in samples).items()))


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


def load_comparison_reports(paths: Sequence[Path]) -> list[dict[str, object]]:
    """Load saved JSON benchmark reports only; this intentionally never touches models."""
    if len(paths) < 2:
        raise ValueError("Compare requires at least two benchmark report paths.")
    reports = [load_benchmark_report(path) for path in paths]
    validate_comparable_reports(reports)
    return reports


def load_benchmark_report(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.expanduser().read_text())
    except FileNotFoundError as error:
        raise ValueError(f"Benchmark report does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Benchmark report is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Benchmark report must be an object: {path}")
    return value


def validate_comparable_reports(reports: Sequence[dict[str, object]]) -> None:
    """Reject runs with different corpus identities or fixed decoding settings."""
    if len(reports) < 2:
        raise ValueError("Compare requires at least two benchmark reports.")
    baseline = reports[0]
    baseline_version = baseline.get("benchmark_version")
    baseline_samples = _report_samples(baseline)
    baseline_ids = _sample_ids(baseline_samples)
    baseline_config = _report_mapping(baseline, "config")
    baseline_corpus = _report_mapping(baseline, "corpus")
    baseline_count = baseline_corpus.get("sample_count")
    baseline_categories = baseline_corpus.get("category_counts")

    for index, candidate in enumerate(reports[1:], start=2):
        if candidate.get("benchmark_version") != baseline_version:
            raise ValueError(f"Report {index}: benchmark_version differs from the baseline.")
        candidate_samples = _report_samples(candidate)
        if _sample_ids(candidate_samples) != baseline_ids:
            raise ValueError(f"Report {index}: sample IDs differ from the baseline.")
        candidate_corpus = _report_mapping(candidate, "corpus")
        if candidate_corpus.get("sample_count") != baseline_count:
            raise ValueError(f"Report {index}: corpus sample count differs from the baseline.")
        if candidate_corpus.get("category_counts") != baseline_categories:
            raise ValueError(f"Report {index}: corpus category counts differ from the baseline.")
        candidate_config = _report_mapping(candidate, "config")
        for field in _COMPARABLE_CONFIG_FIELDS:
            if candidate_config.get(field) != baseline_config.get(field):
                raise ValueError(f"Report {index}: config.{field} differs from the baseline.")


def validate_hotword_ab_reports(reports: Sequence[dict[str, object]]) -> None:
    """Require a baseline and candidate differing only in explicit hotwords."""
    validate_comparable_reports(reports)
    if len(reports) != 2:
        raise ValueError("Hotword A/B requires exactly two reports: baseline, then hotwords.")
    baseline, candidate = reports
    baseline_config = _report_mapping(baseline, "config")
    candidate_config = _report_mapping(candidate, "config")
    if baseline_config.get("hotwords"):
        raise ValueError("Hotword A/B baseline must have no hotwords.")
    if not candidate_config.get("hotwords"):
        raise ValueError("Hotword A/B candidate must specify hotwords.")
    baseline_settings = {key: value for key, value in baseline_config.items() if key != "hotwords"}
    candidate_settings = {
        key: value for key, value in candidate_config.items() if key != "hotwords"
    }
    if baseline_settings != candidate_settings:
        raise ValueError("Hotword A/B inference configuration must differ only in hotwords.")
    candidate_samples = _samples_by_id(candidate)
    fields = (
        "reference",
        "normalized_reference",
        "category",
        "source",
        "expected_speech",
        "expected_for_reasoning",
        "audio_duration_seconds",
    )
    for sample in _report_samples(baseline):
        other = candidate_samples[sample["sample_id"]]
        for field in fields:
            if sample.get(field) != other.get(field):
                raise ValueError(f"Hotword A/B sample {sample['sample_id']}: {field} differs.")
        if list(_technical_terms_by_name(sample)) != list(_technical_terms_by_name(other)):
            raise ValueError(f"Hotword A/B sample {sample['sample_id']}: expected terms differ.")


def build_comparison(
    reports: Sequence[dict[str, object]], *, hotword_ab: bool = False
) -> dict[str, object]:
    """Build deterministic aggregate and per-sample deltas from compatible reports."""
    validate_comparable_reports(reports)
    if hotword_ab:
        validate_hotword_ab_reports(reports)
    baseline = reports[0]
    configurations = [_configuration_summary(report) for report in reports]
    baseline_samples = _samples_by_id(baseline)
    comparisons = [
        _compare_candidate(baseline, candidate, baseline_samples) for candidate in reports[1:]
    ]
    return {
        "benchmark_version": baseline["benchmark_version"],
        "baseline": configurations[0],
        "baseline_category_metrics": _category_metrics(baseline),
        "experiment": "hotword_ab" if hotword_ab else "comparison",
        "configurations": configurations,
        "comparisons": comparisons,
    }


def _compare_candidate(
    baseline: dict[str, object],
    candidate: dict[str, object],
    baseline_samples: dict[str, dict[str, object]],
) -> dict[str, object]:
    candidate_samples = _samples_by_id(candidate)
    per_sample = [
        _sample_delta(baseline_samples[sample_id], candidate_samples[sample_id])
        for sample_id in baseline_samples
    ]
    return {
        "configuration": _configuration_label(candidate),
        "deltas": _aggregate_deltas(baseline, candidate),
        "category_metrics": _category_metrics(candidate),
        "sample_changes": per_sample,
        "technical_term_changes": _technical_term_changes(baseline_samples, candidate_samples),
        "noise_samples": _noise_comparison(baseline_samples, candidate_samples),
    }


def _aggregate_deltas(
    baseline: dict[str, object], candidate: dict[str, object]
) -> dict[str, float | None]:
    baseline_aggregate = _report_mapping(baseline, "aggregate")
    candidate_aggregate = _report_mapping(candidate, "aggregate")
    fields = (
        "wer",
        "cer",
        "technical_term_recall",
        "hallucination_rate",
        "median_rtf",
        "p95_rtf",
    )
    return {
        field: _numeric_delta(candidate_aggregate.get(field), baseline_aggregate.get(field))
        for field in fields
    }


def _numeric_delta(candidate: object, baseline: object) -> float | None:
    if candidate is None or baseline is None:
        return None
    return float(candidate) - float(baseline)


def _sample_delta(baseline: dict[str, object], candidate: dict[str, object]) -> dict[str, object]:
    baseline_wer = _error_rate(baseline.get("wer"))
    candidate_wer = _error_rate(candidate.get("wer"))
    baseline_terms = _technical_terms_by_name(baseline)
    candidate_terms = _technical_terms_by_name(candidate)
    return {
        "sample_id": baseline["sample_id"],
        "category": baseline["category"],
        "baseline_hypothesis": baseline["hypothesis"],
        "candidate_hypothesis": candidate["hypothesis"],
        "terms_recovered": [
            term
            for term, matched in baseline_terms.items()
            if not matched and candidate_terms.get(term) is True
        ],
        "terms_regressed": [
            term
            for term, matched in baseline_terms.items()
            if matched and candidate_terms.get(term) is False
        ],
        "highlighted_terms": {
            term: {"baseline": matched, "candidate": candidate_terms.get(term)}
            for term, matched in baseline_terms.items()
            if term.casefold() in {"alembic", "pgvector", "fastapi", "service"}
        },
        "wer_delta": _numeric_delta(candidate_wer, baseline_wer),
        "exact_match_gained": baseline_wer != 0 and candidate_wer == 0,
        "exact_match_lost": baseline_wer == 0 and candidate_wer != 0,
    }


def _technical_term_changes(
    baseline_samples: dict[str, dict[str, object]],
    candidate_samples: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    changes: list[dict[str, object]] = []
    for sample_id, baseline in baseline_samples.items():
        baseline_terms = _technical_terms_by_name(baseline)
        candidate_terms = _technical_terms_by_name(candidate_samples[sample_id])
        for term, baseline_matched in baseline_terms.items():
            candidate_matched = candidate_terms.get(term)
            if candidate_matched is None or candidate_matched == baseline_matched:
                continue
            changes.append(
                {
                    "sample_id": sample_id,
                    "term": term,
                    "change": "matched" if candidate_matched else "missed",
                }
            )
    return changes


def _noise_comparison(
    baseline_samples: dict[str, dict[str, object]],
    candidate_samples: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    return [
        {
            "sample_id": sample_id,
            "baseline_hypothesis": baseline["hypothesis"],
            "candidate_hypothesis": candidate_samples[sample_id]["hypothesis"],
            "baseline_quality_gate_accepted": _quality_gate_accepted(baseline),
            "candidate_quality_gate_accepted": _quality_gate_accepted(candidate_samples[sample_id]),
        }
        for sample_id, baseline in baseline_samples.items()
        if baseline.get("expected_speech") is False
    ]


def _category_metrics(report: dict[str, object]) -> dict[str, dict[str, float | None]]:
    categories: dict[str, list[dict[str, object]]] = {}
    for sample in _report_samples(report):
        categories.setdefault(str(sample["category"]), []).append(sample)
    return {
        category: {
            "wer": _aggregate_error_rate(samples, "wer"),
            "cer": _aggregate_error_rate(samples, "cer"),
            "technical_term_recall": _category_term_recall(samples),
        }
        for category, samples in sorted(categories.items())
    }


def _category_term_recall(samples: Sequence[dict[str, object]]) -> float | None:
    matches = [
        matched
        for sample in samples
        if sample.get("expected_speech")
        for matched in _technical_terms_by_name(sample).values()
    ]
    return sum(matches) / len(matches) if matches else None


def _aggregate_error_rate(samples: Sequence[dict[str, object]], field: str) -> float | None:
    reports = [sample.get(field) for sample in samples if sample.get("expected_speech") is True]
    counts = _sum_error_counts(reports)
    return counts.rate


def _configuration_label(report: dict[str, object]) -> dict[str, object]:
    config = _report_mapping(report, "config")
    return {
        "model": config.get("model"),
        "device": config.get("device"),
        "compute_type": config.get("compute_type"),
        "hotwords": config.get("hotwords"),
    }


def _configuration_summary(report: dict[str, object]) -> dict[str, object]:
    aggregate = _report_mapping(report, "aggregate")
    quality_gate = aggregate.get("quality_gate")
    quality = quality_gate if isinstance(quality_gate, dict) else {}
    return {
        **_configuration_label(report),
        "metrics": {
            "wer": aggregate.get("wer"),
            "cer": aggregate.get("cer"),
            "technical_term_recall": aggregate.get("technical_term_recall"),
            "noise_hallucinations": aggregate.get("noise_hallucinations"),
            "noise_samples": aggregate.get("noise_samples"),
            "hallucination_rate": aggregate.get("hallucination_rate"),
            "false_accept": quality.get("false_accept"),
            "false_reject": quality.get("false_reject"),
            "median_rtf": aggregate.get("median_rtf"),
            "p95_rtf": aggregate.get("p95_rtf"),
            "model_load_ms": aggregate.get("model_load_ms"),
            "first_transcription_ms": aggregate.get("first_transcription_ms"),
        },
    }


def _report_mapping(report: dict[str, object], field: str) -> dict[str, object]:
    value = report.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"Benchmark report is missing an object {field!r} field.")
    return value


def _report_samples(report: dict[str, object]) -> list[dict[str, object]]:
    samples = report.get("samples")
    if not isinstance(samples, list) or not all(isinstance(sample, dict) for sample in samples):
        raise ValueError("Benchmark report is missing a samples array.")
    return samples


def _sample_ids(samples: Sequence[dict[str, object]]) -> list[str]:
    ids = [sample.get("sample_id") for sample in samples]
    if not all(isinstance(sample_id, str) for sample_id in ids):
        raise ValueError("Benchmark report samples must have string sample_id values.")
    return [str(sample_id) for sample_id in ids]


def _samples_by_id(report: dict[str, object]) -> dict[str, dict[str, object]]:
    samples = _report_samples(report)
    return {str(sample["sample_id"]): sample for sample in samples}


def _error_rate(value: object) -> float | None:
    return (
        float(value["rate"]) if isinstance(value, dict) and value.get("rate") is not None else None
    )


def _technical_terms_by_name(sample: dict[str, object]) -> dict[str, bool]:
    terms = sample.get("technical_terms")
    if not isinstance(terms, list):
        return {}
    return {
        str(term["term"]): term.get("matched") is True
        for term in terms
        if isinstance(term, dict) and isinstance(term.get("term"), str)
    }


def _quality_gate_accepted(sample: dict[str, object]) -> bool | None:
    gate = sample.get("quality_gate")
    return gate.get("accepted_for_reasoning") is True if isinstance(gate, dict) else None


def write_report(report: dict[str, object], output_path: Path, *, overwrite: bool) -> None:
    output = output_path.expanduser()
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Benchmark output already exists: {output}. Use --overwrite to replace it."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def dry_run_summary(corpus: BenchmarkCorpus, config: STTBenchmarkConfig) -> str:
    categories = Counter(sample.category for sample in corpus.samples)
    speech = sum(sample.expected_speech for sample in corpus.samples)
    return (
        "STT benchmark dry run\n"
        f"samples: {len(corpus.samples)}\n"
        f"speech: {speech}\n"
        f"silence/noise: {len(corpus.samples) - speech}\n"
        f"categories: {dict(sorted(categories.items()))}\n"
        f"config: {asdict(config)}"
    )


def format_summary(report: dict[str, object]) -> str:
    config = report["config"]
    corpus = report["corpus"]
    aggregate = report["aggregate"]
    quality_gate = aggregate["quality_gate"]
    return (
        "STT benchmark complete\n\n"
        "Configuration\n"
        f"  model: {config['model']}\n"
        f"  device: {config['device']}\n"
        f"  compute_type: {config['compute_type']}\n\n"
        f"  language: {config['language']}\n\n"
        "Corpus\n"
        f"  samples: {corpus['sample_count']}\n"
        f"  categories: {corpus['category_counts']}\n"
        f"  audio: {aggregate['total_audio_seconds']:.2f}s\n\n"
        "Accuracy\n"
        f"  WER: {_format_rate(aggregate['wer'])}\n"
        f"  CER: {_format_rate(aggregate['cer'])}\n"
        f"  technical term recall: {_format_rate(aggregate['technical_term_recall'])}\n\n"
        "Silence/noise\n"
        f"  hallucinations: {aggregate['noise_hallucinations']} / {aggregate['noise_samples']}\n\n"
        "Quality gate\n"
        f"  false accepts: {quality_gate['false_accept']}\n"
        f"  false rejects: {quality_gate['false_reject']}\n\n"
        "Performance\n"
        f"  mean RTF: {_format_decimal(aggregate['mean_rtf'])}\n"
        f"  median RTF: {_format_decimal(aggregate['median_rtf'])}\n"
        f"  p95 RTF: {_format_decimal(aggregate['p95_rtf'])}\n"
        f"  model load: {aggregate['model_load_ms']}ms\n"
        f"  first transcription: {aggregate['first_transcription_ms']}ms"
    )


def format_sample_details(report: dict[str, object]) -> str:
    """Print saved baseline results without importing or running an inference model."""
    lines = [format_summary(report)]
    for category, metrics in report.get("category_metrics", {}).items():
        lines.append(
            f"\nCategory {category}: WER={_format_rate(metrics['wer'])} "
            f"CER={_format_rate(metrics['cer'])} "
            f"technical-term recall={_format_rate(metrics['technical_term_recall'])} "
            f"mean/median/p95 RTF={_format_decimal(metrics['mean_rtf'])}/"
            f"{_format_decimal(metrics['median_rtf'])}/{_format_decimal(metrics['p95_rtf'])}"
        )
    for sample in _report_samples(report):
        matched = [item["term"] for item in sample["technical_terms"] if item["matched"]]
        missed = [item["term"] for item in sample["technical_terms"] if not item["matched"]]
        lines.extend(
            [
                f"\n{sample['sample_id']} ({sample['category']})",
                f"  reference: {sample['reference']}",
                f"  hypothesis: {sample['hypothesis']}",
                f"  WER: {_format_rate(_error_rate(sample['wer']))}",
                f"  CER: {_format_rate(_error_rate(sample['cer']))}",
                f"  matched terms: {matched}",
                f"  missed terms: {missed}",
                f"  no_speech_prob: {sample['no_speech_prob']}",
                f"  avg_logprob: {sample['avg_logprob']}",
                f"  compression_ratio: {sample['compression_ratio']}",
                f"  RTF: {_format_decimal(sample['rtf'])}",
            ]
        )
    return "\n".join(lines)


def format_comparison(comparison: dict[str, object]) -> str:
    """Render a deliberately score-free table; decisions remain a human review step."""
    configurations = comparison["configurations"]
    candidate_comparisons = comparison["comparisons"]
    if not isinstance(configurations, list) or not isinstance(candidate_comparisons, list):
        raise ValueError("Invalid comparison data.")
    lines = [
        "STT benchmark comparison",
        "",
        "Config                     WER  CER Tech Halluc. FA FR MedRTF P95RTF Load First",
        "-----------------------------------------------------------------------------------------------------",
    ]
    for configuration in configurations:
        if not isinstance(configuration, dict):
            raise ValueError("Invalid comparison configuration.")
        metrics = configuration.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Invalid comparison metrics.")
        label = " ".join(
            str(configuration.get(field, "?")) for field in ("model", "device", "compute_type")
        )
        lines.append(
            f"{label[:34]:34} "
            f"{_format_rate(metrics.get('wer')):>6} "
            f"{_format_rate(metrics.get('cer')):>6} "
            f"{_format_rate(metrics.get('technical_term_recall')):>6} "
            f"{_format_hallucinations(metrics):>8} "
            f"{str(metrics.get('false_accept', 'n/a')):>3} "
            f"{str(metrics.get('false_reject', 'n/a')):>3} "
            f"{_format_decimal(metrics.get('median_rtf')):>11} "
            f"{_format_decimal(metrics.get('p95_rtf')):>8} "
            f"{_format_milliseconds(metrics.get('model_load_ms')):>5} "
            f"{_format_milliseconds(metrics.get('first_transcription_ms')):>5}"
        )
    if comparison.get("experiment") == "hotword_ab":
        lines.extend(["", "Baseline: no hotwords", "Candidate: explicit hotwords"])
        lines.append(f"  hotwords: {configurations[1].get('hotwords')}")
    lines.extend(["", "Candidate deltas versus the first report:"])
    for configuration, candidate in zip(configurations[1:], candidate_comparisons, strict=True):
        if not isinstance(configuration, dict) or not isinstance(candidate, dict):
            raise ValueError("Invalid comparison configuration.")
        deltas = candidate.get("deltas")
        if not isinstance(deltas, dict):
            raise ValueError("Invalid comparison deltas.")
        label = str(configuration.get("model", "?"))
        lines.append(
            f"  {label}: WER {_format_signed_rate(deltas.get('wer'))}, "
            f"CER {_format_signed_rate(deltas.get('cer'))}, "
            f"technical recall {_format_signed_rate(deltas.get('technical_term_recall'))}, "
            f"hallucination rate {_format_signed_rate(deltas.get('hallucination_rate'))}, "
            f"median RTF {_format_signed_decimal(deltas.get('median_rtf'))}, "
            f"p95 RTF {_format_signed_decimal(deltas.get('p95_rtf'))}"
        )
        if comparison.get("experiment") == "hotword_ab":
            lines.append("\nCategories (baseline -> hotwords):")
            for category, metrics in candidate["category_metrics"].items():
                baseline_metrics = comparison["baseline_category_metrics"][category]
                lines.append(
                    f"  {category}: WER {_format_rate(baseline_metrics['wer'])} -> "
                    f"{_format_rate(metrics['wer'])}; "
                    f"CER {_format_rate(baseline_metrics['cer'])} -> "
                    f"{_format_rate(metrics['cer'])}; technical recall "
                    f"{_format_rate(baseline_metrics['technical_term_recall'])} -> "
                    f"{_format_rate(metrics['technical_term_recall'])}"
                )
            lines.append("\nSamples:")
            for sample in candidate["sample_changes"]:
                lines.extend(
                    [
                        f"  {sample['sample_id']} ({sample['category']})",
                        f"    baseline: {sample['baseline_hypothesis']}",
                        f"    hotwords: {sample['candidate_hypothesis']}",
                        f"    recovered: {sample['terms_recovered']}",
                        f"    REGRESSED: {sample['terms_regressed']}",
                    ]
                )
                for term, match in sample["highlighted_terms"].items():
                    lines.append(
                        f"    HIGHLIGHT {term}: baseline={match['baseline']} "
                        f"hotwords={match['candidate']}"
                    )
    lines.append("")
    lines.append("Negative WER/CER/hallucination/RTF deltas are improvements;")
    lines.append("positive technical recall is an improvement.")
    return "\n".join(lines)


def _format_rate(value: object) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.1f}%"


def _format_decimal(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def _format_signed_rate(value: object) -> str:
    return "n/a" if value is None else f"{float(value):+.1%}"


def _format_signed_decimal(value: object) -> str:
    return "n/a" if value is None else f"{float(value):+.3f}"


def _format_hallucinations(metrics: dict[str, object]) -> str:
    hallucinations = metrics.get("noise_hallucinations")
    samples = metrics.get("noise_samples")
    return "n/a" if hallucinations is None or samples is None else f"{hallucinations}/{samples}"


def _format_milliseconds(value: object) -> str:
    return "n/a" if value is None else f"{int(value)}ms"


def analyze_no_speech_prob(report: dict[str, object]) -> dict[str, dict[str, float | int | None]]:
    """Describe existing Whisper diagnostics only; this does not set a production threshold."""
    groups: dict[str, list[float]] = {"speech": [], "noise": []}
    for sample in _report_samples(report):
        value = sample.get("no_speech_prob")
        if value is None:
            continue
        groups["speech" if sample.get("expected_speech") is True else "noise"].append(float(value))
    return {
        name: {
            "count": len(values),
            "min": min(values) if values else None,
            "median": statistics.median(values) if values else None,
            "max": max(values) if values else None,
        }
        for name, values in groups.items()
    }


def format_no_speech_analysis(analysis: dict[str, dict[str, float | int | None]]) -> str:
    lines = ["Whisper no_speech_prob analysis (exploratory; no threshold is applied)"]
    for name in ("speech", "noise"):
        values = analysis[name]
        lines.append(
            f"  {name}: count={values['count']} min={_format_decimal(values['min'])} "
            f"median={_format_decimal(values['median'])} max={_format_decimal(values['max'])}"
        )
    return "\n".join(lines)


def _elapsed_ms(started: float) -> int:
    return round((perf_counter() - started) * 1_000)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a local Meeting Copilot STT benchmark.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="Validate or run an STT benchmark corpus.")
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--model", default=STTBenchmarkConfig.model)
    run.add_argument("--device", default=STTBenchmarkConfig.device)
    run.add_argument("--compute-type", default=STTBenchmarkConfig.compute_type)
    run.add_argument("--language", default=STTBenchmarkConfig.language)
    run.add_argument("--hotwords", default=None, help="Explicit benchmark-only terminology hints.")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--overwrite", action="store_true")
    saved_report = subcommands.add_parser(
        "report", help="Print a saved STT baseline without inference."
    )
    saved_report.add_argument("report", type=Path)
    subcommands.add_parser(
        "gpu-check", help="Inspect CTranslate2 CUDA visibility without loading Whisper."
    )
    compare = subcommands.add_parser(
        "compare", help="Compare compatible saved benchmark reports without loading Whisper."
    )
    compare.add_argument("reports", nargs="+", type=Path)
    compare.add_argument("--output", type=Path)
    compare.add_argument("--overwrite", action="store_true")
    compare.add_argument(
        "--hotword-ab", action="store_true", help="Require only hotwords to differ."
    )
    vad_compare = subcommands.add_parser(
        "vad-compare",
        help="Compare production WebRTC VAD with bundled faster-whisper Silero VAD.",
    )
    vad_compare.add_argument("--manifest", required=True, type=Path)
    vad_compare.add_argument("--output", type=Path)
    vad_compare.add_argument("--overwrite", action="store_true")
    hard_negative_vad = subcommands.add_parser(
        "vad-hard-negative",
        help="Run configured Silero VAD against captured WebRTC-positive speech and noise WAVs.",
    )
    hard_negative_vad.add_argument(
        "--speech",
        required=True,
        nargs="+",
        type=Path,
        help="Captured WAVs known to contain speech.",
    )
    hard_negative_vad.add_argument(
        "--noise",
        required=True,
        nargs="+",
        type=Path,
        help="Captured WebRTC-positive WAVs expected to be noise.",
    )
    no_speech = subcommands.add_parser(
        "no-speech-analysis",
        help="Analyze existing Whisper no_speech_prob fields without loading Whisper.",
    )
    no_speech.add_argument("report", type=Path)
    args = parser.parse_args(argv)

    if args.command == "report":
        print(format_sample_details(load_benchmark_report(args.report)))
        return

    if args.command == "gpu-check":
        print(format_gpu_preflight(collect_gpu_preflight()))
        return
    if args.command == "compare":
        comparison = build_comparison(
            load_comparison_reports(args.reports), hotword_ab=args.hotword_ab
        )
        if args.output:
            write_report(comparison, args.output, overwrite=args.overwrite)
        print(format_comparison(comparison))
        return
    if args.command == "vad-compare":
        from meeting_copilot_backend.vad_benchmark import run_cli

        print(run_cli(args.manifest, args.output, args.overwrite))
        return
    if args.command == "vad-hard-negative":
        from meeting_copilot_backend.vad_benchmark import (
            format_hard_negative_silero_check,
            run_hard_negative_silero_check,
        )

        report = run_hard_negative_silero_check(args.speech, args.noise)
        print(format_hard_negative_silero_check(report))
        return
    if args.command == "no-speech-analysis":
        print(format_no_speech_analysis(analyze_no_speech_prob(load_benchmark_report(args.report))))
        return

    config = STTBenchmarkConfig(
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        hotwords=args.hotwords.strip() or None if args.hotwords is not None else None,
    )
    corpus = load_corpus(args.manifest)
    if args.dry_run:
        print(dry_run_summary(corpus, config))
        return

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Benchmark output already exists: {args.output}. Use --overwrite to replace it."
        )
    report = STTBenchmarkRunner(config).run(corpus)
    write_report(report, args.output, overwrite=args.overwrite)
    print(format_sample_details(report))


if __name__ == "__main__":
    main()
