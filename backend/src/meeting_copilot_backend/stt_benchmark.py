"""Reproducible local benchmark harness for the production STT inference path."""

from __future__ import annotations

import argparse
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

    def transcription_config(self) -> TranscriptionConfig:
        return TranscriptionConfig(
            model_name=self.model,
            language=self.language,
            device=self.device,
            compute_type=self.compute_type,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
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


class BenchmarkTranscriber(Protocol):
    def load(self) -> None: ...

    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription: ...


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
    reference = _required_string(value["reference"], "reference", line_number)
    expected_speech = _required_bool(value["expected_speech"], "expected_speech", line_number)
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
    """NFKC/casefold text, remove ordinary punctuation, then collapse whitespace."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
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
    ) -> None:
        self._config = config
        self._transcriber_factory = transcriber_factory
        self._quality_gate = quality_gate or TranscriptQualityGate()

    def run(self, corpus: BenchmarkCorpus) -> dict[str, object]:
        transcriber = self._transcriber_factory(self._config.transcription_config())
        load_started = perf_counter()
        transcriber.load()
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
            "corpus": {
                "manifest": str(corpus.manifest_path),
                "sample_count": len(corpus.samples),
                "category_counts": dict(
                    sorted(Counter(sample.category for sample in corpus.samples).items())
                ),
            },
            "aggregate": aggregate,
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
        f"  median RTF: {_format_decimal(aggregate['median_rtf'])}\n"
        f"  p95 RTF: {_format_decimal(aggregate['p95_rtf'])}\n"
        f"  model load: {aggregate['model_load_ms']}ms"
    )


def _format_rate(value: object) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.1f}%"


def _format_decimal(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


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
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = STTBenchmarkConfig(
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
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
    print(format_summary(report))


if __name__ == "__main__":
    main()
