"""Isolated EN/RU terminology A/B benchmark; production STT configuration is untouched."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from meeting_copilot_backend.stt_benchmark import (
    BenchmarkCorpus,
    BenchmarkSample,
    STTBenchmarkConfig,
    STTBenchmarkRunner,
    character_error_counts,
    normalize_metric_text,
    percentile,
    validate_wav,
    word_error_counts,
)
from meeting_copilot_backend.stt_terminology import CORE_GLOSSARY, core_hotwords
from meeting_copilot_backend.transcription import TranscriptionConfig

MODES = ("baseline", "core")
PROFILE_BY_LANGUAGE = {"en": "cuda", "ru": "cuda_ru"}
OUTPUT_STEM = "stt_terminology_benchmark"
INTERESTING_TERMS = {"access token", "backend", "Docker Compose", "pgvector", "FastAPI"}


@dataclass(frozen=True)
class TerminologyCase:
    id: str
    language: str
    category: str
    reference: str
    expected_terms: tuple[str, ...]
    audio_path: Path


def normalized_tokens(text: str) -> list[str]:
    """NFKC/casefold, ё=е, punctuation as spaces; only Fast API is an alias."""
    words = normalize_metric_text(text).split()
    result: list[str] = []
    index = 0
    while index < len(words):
        if words[index : index + 2] == ["fast", "api"]:
            result.append("fastapi")
            index += 2
        else:
            result.append(words[index])
            index += 1
    return result


def contains_term(text: str, term: str) -> bool:
    words, target = normalized_tokens(text), normalized_tokens(term)
    return any(words[index : index + len(target)] == target for index in range(len(words)))


def _exact_surface(reference: str, term: str) -> str:
    match = re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", reference, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Reference does not contain the expected term {term!r}.")
    return match.group()


def exact_term_match(reference: str, hypothesis: str, term: str) -> bool:
    surface = _exact_surface(reference, term)
    return re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", hypothesis) is not None


def load_manifest(path: Path) -> tuple[TerminologyCase, ...]:
    """Validate references without requiring WAVs, so dry-run works before recording."""
    manifest = path.expanduser().resolve()
    if not manifest.is_file():
        raise ValueError(f"Manifest does not exist: {manifest}")
    cases: list[TerminologyCase] = []
    seen: set[str] = set()
    root = manifest.parent
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Manifest line {line_number}: malformed JSON.") from error
        if not isinstance(item, dict):
            raise ValueError(f"Manifest line {line_number}: expected an object.")
        required = {"id", "audio", "language", "category", "reference", "expected_terms"}
        if set(item) != required:
            raise ValueError(f"Manifest line {line_number}: expected fields {sorted(required)}.")
        sample_id, audio, language = item["id"], item["audio"], item["language"]
        category, reference, expected = (
            item["category"],
            item["reference"],
            item["expected_terms"],
        )
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"Manifest line {line_number}: invalid or duplicate id.")
        if (
            not isinstance(language, str)
            or language not in PROFILE_BY_LANGUAGE
            or not isinstance(category, str)
            or category not in {"terminology", "control"}
        ):
            raise ValueError(f"Manifest line {line_number}: invalid language/category.")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"Manifest line {line_number}: reference must be non-empty.")
        if (
            not isinstance(expected, list)
            or not all(isinstance(term, str) for term in expected)
            or any(term not in CORE_GLOSSARY for term in expected)
            or len(expected) != len(set(expected))
            or bool(expected) != (category == "terminology")
        ):
            raise ValueError(f"Manifest line {line_number}: invalid expected_terms.")
        if not isinstance(audio, str) or not audio or Path(audio).suffix.casefold() != ".wav":
            raise ValueError(f"Manifest line {line_number}: audio must be a relative WAV path.")
        audio_path = (root / audio).resolve()
        if not audio_path.is_relative_to(root):
            raise ValueError(f"Manifest line {line_number}: audio path escapes manifest directory.")
        actual_terms = {term for term in CORE_GLOSSARY if contains_term(reference, term)}
        if actual_terms != set(expected):
            raise ValueError(
                f"Manifest line {line_number}: expected_terms must exactly match glossary "
                f"terms in reference ({sorted(actual_terms)})."
            )
        for term in expected:
            _exact_surface(reference, term)
        seen.add(sample_id)
        cases.append(
            TerminologyCase(sample_id, language, category, reference, tuple(expected), audio_path)
        )
    if not cases:
        raise ValueError("Manifest has no cases.")
    return tuple(cases)


def benchmark_config(language: str, profile: str, mode: str) -> STTBenchmarkConfig:
    resolved = PROFILE_BY_LANGUAGE[language] if profile == "local_hq" else profile
    if resolved != PROFILE_BY_LANGUAGE[language]:
        raise ValueError(f"Profile {profile!r} is not the high-quality {language} profile.")
    hotwords = core_hotwords() if mode == "core" else None
    live = TranscriptionConfig.from_environment(
        {"STT_PROFILE": resolved, "STT_HOTWORDS": hotwords or ""}
    )
    return STTBenchmarkConfig(
        model=live.model_name,
        device=live.device,
        compute_type=live.compute_type,
        language=live.language,
        beam_size=live.beam_size,
        vad_filter=live.vad_filter,
        condition_on_previous_text=live.condition_on_previous_text,
        hotwords=hotwords,
    )


def _corpus(cases: Sequence[TerminologyCase], manifest: Path) -> BenchmarkCorpus:
    return BenchmarkCorpus(
        manifest_path=manifest.resolve(),
        root=manifest.resolve().parent,
        samples=tuple(
            BenchmarkSample(
                id=case.id,
                audio_path=case.audio_path,
                source="microphone",
                category=case.category,
                reference=case.reference,
                expected_speech=True,
                expected_for_reasoning=True,
                technical_terms=case.expected_terms,
            )
            for case in cases
        ),
    )


def _alignment(reference: list[str], hypothesis: list[str]) -> list[str]:
    """Classify reference-token edits for missed target-term substitution/deletion counts."""
    rows = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for i in range(len(reference) + 1):
        rows[i][0] = i
    for j in range(len(hypothesis) + 1):
        rows[0][j] = j
    for i in range(1, len(reference) + 1):
        for j in range(1, len(hypothesis) + 1):
            rows[i][j] = min(
                rows[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                rows[i - 1][j] + 1,
                rows[i][j - 1] + 1,
            )
    operations = ["deletion"] * len(reference)
    i, j = len(reference), len(hypothesis)
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and rows[i][j] == rows[i - 1][j - 1]:
            operations[i - 1] = "match"
            i -= 1
            j -= 1
        elif i and j and rows[i][j] == rows[i - 1][j - 1] + 1:
            operations[i - 1] = "substitution"
            i -= 1
            j -= 1
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return operations


def _miss_kind(case: TerminologyCase, hypothesis: str, term: str) -> str:
    reference_words = normalize_metric_text(case.reference).split()
    target = normalize_metric_text(term).split()
    start = next(
        index
        for index in range(len(reference_words))
        if reference_words[index : index + len(target)] == target
    )
    operations = _alignment(reference_words, normalize_metric_text(hypothesis).split())
    span = operations[start : start + len(target)]
    return "substitution" if "substitution" in span or "deletion" not in span else "deletion"


def possible_ru_to_en_translation(case: TerminologyCase, hypothesis: str) -> bool:
    if case.language != "ru":
        return False
    reference_cyrillic = sum("а" <= char.casefold() <= "я" for char in case.reference)
    hypothesis_cyrillic = sum("а" <= char.casefold() <= "я" for char in hypothesis)
    latin_words = re.findall(r"\b[A-Za-z]{2,}\b", hypothesis)
    return (
        reference_cyrillic >= 10
        and len(latin_words) >= 3
        and (hypothesis_cyrillic < max(2, reference_cyrillic * 0.2))
    )


def score_case(case: TerminologyCase, hypothesis: str, rtf: float | None = None) -> dict:
    wer = word_error_counts(case.reference, hypothesis)
    cer = character_error_counts(case.reference, hypothesis)
    terms = [
        {
            "term": term,
            "exact": exact_term_match(case.reference, hypothesis, term),
            "normalized": contains_term(hypothesis, term),
            "miss_kind": None
            if contains_term(hypothesis, term)
            else _miss_kind(case, hypothesis, term),
        }
        for term in case.expected_terms
    ]
    unexpected = [
        term
        for term in CORE_GLOSSARY
        if term not in case.expected_terms and contains_term(hypothesis, term)
    ]
    return {
        "hypothesis": hypothesis,
        "wer": asdict(wer) | {"rate": wer.rate},
        "cer": asdict(cer) | {"rate": cer.rate},
        "terms": terms,
        "matched_terms_exact": [item["term"] for item in terms if item["exact"]],
        "matched_terms_normalized": [item["term"] for item in terms if item["normalized"]],
        "unexpected_terms": unexpected,
        "possible_ru_to_en_translation": possible_ru_to_en_translation(case, hypothesis),
        "rtf": rtf,
    }


def _aggregate(cases: Sequence[TerminologyCase], scored: Mapping[str, dict]) -> dict:
    selected = [scored[case.id] for case in cases]
    reference_words = sum(row["wer"]["reference_units"] for row in selected)
    reference_chars = sum(row["cer"]["reference_units"] for row in selected)
    word_errors = sum(
        row["wer"]["substitutions"] + row["wer"]["deletions"] + row["wer"]["insertions"]
        for row in selected
    )
    char_errors = sum(
        row["cer"]["substitutions"] + row["cer"]["deletions"] + row["cer"]["insertions"]
        for row in selected
    )
    term_rows = [item for row in selected for item in row["terms"]]
    exact = sum(item["exact"] for item in term_rows)
    normalized = sum(item["normalized"] for item in term_rows)
    unexpected = sum(len(row["unexpected_terms"]) for row in selected)
    controls = [scored[case.id] for case in cases if case.category == "control"]
    control_words = sum(row["wer"]["reference_units"] for row in controls)
    control_chars = sum(row["cer"]["reference_units"] for row in controls)
    rtfs = [row["rtf"] for row in selected if row["rtf"] is not None]
    per_term = {
        term: {
            "expected": sum(item["term"] == term for item in term_rows),
            "exact": sum(item["term"] == term and item["exact"] for item in term_rows),
            "normalized": sum(item["term"] == term and item["normalized"] for item in term_rows),
            "substitutions": sum(
                item["term"] == term and item["miss_kind"] == "substitution" for item in term_rows
            ),
            "deletions": sum(
                item["term"] == term and item["miss_kind"] == "deletion" for item in term_rows
            ),
            "unexpected": sum(term in row["unexpected_terms"] for row in selected),
        }
        for term in CORE_GLOSSARY
    }
    return {
        "sample_count": len(selected),
        "wer": word_errors / reference_words if reference_words else None,
        "cer": char_errors / reference_chars if reference_chars else None,
        "control_wer": (
            sum(
                row["wer"]["substitutions"] + row["wer"]["deletions"] + row["wer"]["insertions"]
                for row in controls
            )
            / control_words
            if control_words
            else None
        ),
        "control_cer": (
            sum(
                row["cer"]["substitutions"] + row["cer"]["deletions"] + row["cer"]["insertions"]
                for row in controls
            )
            / control_chars
            if control_chars
            else None
        ),
        "exact_term_recall": exact / len(term_rows) if term_rows else None,
        "normalized_term_recall": normalized / len(term_rows) if term_rows else None,
        "term_precision": normalized / (normalized + unexpected)
        if normalized + unexpected
        else None,
        "term_substitutions": sum(item["miss_kind"] == "substitution" for item in term_rows),
        "term_deletions": sum(item["miss_kind"] == "deletion" for item in term_rows),
        "control_hallucinated_terms": sum(len(row["unexpected_terms"]) for row in controls),
        "possible_ru_to_en_translation_count": sum(
            row["possible_ru_to_en_translation"] for row in selected
        ),
        "median_rtf": statistics.median(rtfs) if rtfs else None,
        "p95_rtf": percentile(rtfs, 0.95) if rtfs else None,
        "per_term": per_term,
    }


def _regression_flags(case: TerminologyCase, baseline: dict | None, core: dict | None) -> list[str]:
    if core is None:
        return []
    flags = []
    if core["unexpected_terms"]:
        flags.append(
            "control_glossary_hallucination"
            if case.category == "control"
            else "unexpected_glossary_term"
        )
    if core["possible_ru_to_en_translation"] and not (
        baseline and baseline["possible_ru_to_en_translation"]
    ):
        flags.append("possible_ru_to_en_translation")
    if baseline is None:
        return flags
    if case.category == "control":
        if core["wer"]["rate"] - baseline["wer"]["rate"] >= 0.15:
            flags.append("control_wer_regression")
        if core["cer"]["rate"] - baseline["cer"]["rate"] >= 0.08:
            flags.append("control_cer_regression")
    if set(baseline["matched_terms_normalized"]) - set(core["matched_terms_normalized"]):
        flags.append("target_term_lost")
    if set(core["unexpected_terms"]) - set(baseline["unexpected_terms"]):
        flags.append("glossary_term_introduced")
    if core["wer"]["rate"] - baseline["wer"]["rate"] >= 0.25:
        flags.append("large_utterance_wer_regression")
    return flags


def build_report(
    cases: Sequence[TerminologyCase],
    observations: Mapping[tuple[str, str], Mapping[str, tuple[str, float | None]]],
    *,
    manifest: Path,
    profile: str,
) -> dict:
    modes = [mode for mode in MODES if any(key[1] == mode for key in observations)]
    languages = sorted({case.language for case in cases})
    samples = []
    scored_by_language_mode: dict[tuple[str, str], dict[str, dict]] = {}
    for language in languages:
        for mode in modes:
            if (language, mode) not in observations:
                continue
            scored_by_language_mode[language, mode] = {
                case.id: score_case(case, *observations[language, mode][case.id])
                for case in cases
                if case.language == language
            }
    for case in cases:
        scored = {
            mode: scored_by_language_mode[case.language, mode][case.id]
            for mode in modes
            if (case.language, mode) in scored_by_language_mode
        }
        samples.append(
            {
                "language": case.language,
                "utterance_id": case.id,
                "category": case.category,
                "reference": case.reference,
                "expected_terms": list(case.expected_terms),
                "baseline": scored.get("baseline"),
                "core": scored.get("core"),
                "regression_flags": _regression_flags(
                    case, scored.get("baseline"), scored.get("core")
                ),
            }
        )
    aggregate = {
        language: {
            mode: _aggregate(
                [case for case in cases if case.language == language],
                scored_by_language_mode[language, mode],
            )
            for mode in modes
            if (language, mode) in scored_by_language_mode
        }
        for language in languages
    }
    overall = {
        mode: _aggregate(
            [case for case in cases if (case.language, mode) in scored_by_language_mode],
            {
                sample_id: row
                for (language, candidate_mode), rows in scored_by_language_mode.items()
                if candidate_mode == mode
                for sample_id, row in rows.items()
            },
        )
        for mode in modes
    }
    flags = Counter(flag for sample in samples for flag in sample["regression_flags"])
    comparison = (
        {language: _metric_deltas(metrics) for language, metrics in aggregate.items()}
        | {"overall": _metric_deltas(overall)}
        if len(modes) == 2
        else {}
    )
    decision = _decision(overall, aggregate, flags) if len(modes) == 2 else "not_evaluated"
    recommendations = (
        _recommendations(samples)
        if len(modes) == 2
        else {term: "uncertain" for term in CORE_GLOSSARY}
    )
    interesting = [
        sample["utterance_id"]
        for sample in samples
        if sample["regression_flags"]
        or any(
            term in INTERESTING_TERMS
            and (
                sample[mode]
                and any(
                    item["term"] == term and not item["normalized"]
                    for item in sample[mode]["terms"]
                )
            )
            for term in sample["expected_terms"]
            for mode in modes
        )
    ]
    return {
        "benchmark_version": 1,
        "manifest": str(manifest.resolve()),
        "profile": profile,
        "glossary": list(CORE_GLOSSARY),
        "core_hotwords": core_hotwords(),
        "baseline_hotwords": None,
        "modes": modes,
        "aggregate": aggregate,
        "overall": overall,
        "comparison": comparison,
        "regression_flag_counts": dict(flags),
        "decision": decision,
        "term_recommendations": recommendations,
        "interesting_failures": interesting,
        "samples": samples,
    }


def _metric_deltas(metrics: dict) -> dict:
    baseline, core = metrics["baseline"], metrics["core"]
    keys = (
        "wer",
        "cer",
        "control_wer",
        "control_cer",
        "exact_term_recall",
        "normalized_term_recall",
        "median_rtf",
        "p95_rtf",
    )
    deltas = {
        key: core[key] - baseline[key]
        if core[key] is not None and baseline[key] is not None
        else None
        for key in keys
    }
    base_rtf, rtf_delta = baseline["median_rtf"], deltas["median_rtf"]
    deltas["meaningful_median_rtf_delta"] = (
        abs(rtf_delta / base_rtf) >= 0.1 if rtf_delta is not None and base_rtf else None
    )
    return deltas


def _decision(overall: dict, aggregate: dict, flags: Counter[str]) -> str:
    baseline, core = overall["baseline"], overall["core"]
    if core["control_hallucinated_terms"] or flags["possible_ru_to_en_translation"]:
        return "unsafe"
    gain = core["normalized_term_recall"] - baseline["normalized_term_recall"]
    per_language_deltas = [_metric_deltas(metrics) for metrics in aggregate.values()]
    broad_control_regression = any(
        (deltas["control_wer"] is not None and deltas["control_wer"] >= 0.30)
        or (deltas["control_cer"] is not None and deltas["control_cer"] >= 0.15)
        for deltas in per_language_deltas
    )
    if broad_control_regression:
        return "unsafe"
    control_regression = any(
        (deltas["control_wer"] is not None and deltas["control_wer"] >= 0.05)
        or (deltas["control_cer"] is not None and deltas["control_cer"] >= 0.03)
        for deltas in per_language_deltas
    )
    if gain >= 0.05 and not control_regression and not flags["target_term_lost"]:
        return "strong_win"
    if gain > 0 and (
        control_regression or flags["target_term_lost"] or flags["unexpected_glossary_term"]
    ):
        return "mixed"
    return "no_benefit"


def _recommendations(samples: Sequence[dict]) -> dict[str, str]:
    result = {}
    for term in CORE_GLOSSARY:
        gained = lost = spurious = 0
        for sample in samples:
            baseline, core = sample["baseline"], sample["core"]
            if baseline is None or core is None:
                continue
            if term in sample["expected_terms"]:
                before = term in baseline["matched_terms_normalized"]
                after = term in core["matched_terms_normalized"]
                gained += after and not before
                lost += before and not after
            elif term in core["unexpected_terms"] and term not in baseline["unexpected_terms"]:
                spurious += 1
        result[term] = (
            "remove"
            if spurious or lost > gained
            else "keep"
            if gained and not lost
            else "uncertain"
        )
    return result


def _markdown_cell(value: object) -> str:
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")


def _term_fraction(value: dict | None, key: str) -> str:
    return f"{value[key]}/{value['expected']}" if value else "—"


def _sample_rates(value: dict | None) -> str:
    return f"{value['wer']['rate']:.3f}/{value['cer']['rate']:.3f}" if value else "—"


def format_report(report: dict) -> str:
    lines = [
        "# Domain terminology STT benchmark",
        "",
        f"Decision: **{report['decision']}**. Production STT remains unchanged.",
        "",
        f"Core faster-whisper hotwords: `{report['core_hotwords']}`",
        "Baseline omits the hotwords argument.",
        "",
        "## Per-language metrics",
        "",
        "| Language | Mode | WER | CER | Exact recall | Normalized recall | Precision | "
        "Control WER | Control CER | Substitutions | Deletions | Control hallucinations | "
        "Median RTF | p95 RTF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for language, modes in report["aggregate"].items():
        for mode, metrics in modes.items():
            values = [language, mode] + [
                metrics[key]
                for key in (
                    "wer",
                    "cer",
                    "exact_term_recall",
                    "normalized_term_recall",
                    "term_precision",
                    "control_wer",
                    "control_cer",
                    "term_substitutions",
                    "term_deletions",
                    "control_hallucinated_terms",
                    "median_rtf",
                    "p95_rtf",
                )
            ]
            lines.append("| " + " | ".join(_markdown_cell(value) for value in values) + " |")
    if report["comparison"]:
        lines.extend(
            [
                "",
                "## Core minus baseline",
                "",
                "| Language | Normalized recall delta | Control WER delta | Control CER delta | "
                "Median RTF delta | p95 RTF delta | Meaningful RTF delta |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for language, deltas in report["comparison"].items():
            values = [language] + [
                deltas[key]
                for key in (
                    "normalized_term_recall",
                    "control_wer",
                    "control_cer",
                    "median_rtf",
                    "p95_rtf",
                    "meaningful_median_rtf_delta",
                )
            ]
            lines.append("| " + " | ".join(_markdown_cell(value) for value in values) + " |")
    lines.extend(
        [
            "",
            "## Per-term results and recommendation",
            "",
            "| Term | Language | Baseline exact/expected | Baseline normalized/expected | "
            "Core exact/expected | Core normalized/expected | Core substitutions | "
            "Core deletions | Recommendation |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for term in CORE_GLOSSARY:
        for language, modes in report["aggregate"].items():
            baseline = modes.get("baseline", {}).get("per_term", {}).get(term)
            core = modes.get("core", {}).get("per_term", {}).get(term)
            lines.append(
                f"| {term} | {language} | {_term_fraction(baseline, 'exact')} | "
                f"{_term_fraction(baseline, 'normalized')} | {_term_fraction(core, 'exact')} | "
                f"{_term_fraction(core, 'normalized')} | "
                f"{core['substitutions'] if core else '—'} | "
                f"{core['deletions'] if core else '—'} | "
                f"{report['term_recommendations'][term]} |"
            )
    lines.extend(
        [
            "",
            "## Per-utterance comparison",
            "",
            "| Language | ID | Category | Reference | Baseline | Core | Baseline WER/CER | "
            "Core WER/CER | Expected terms | Baseline matched | Core matched | Regression flags |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for sample in report["samples"]:
        baseline, core = sample["baseline"], sample["core"]
        values = [
            sample["language"],
            sample["utterance_id"],
            sample["category"],
            sample["reference"],
            baseline["hypothesis"] if baseline else None,
            core["hypothesis"] if core else None,
            _sample_rates(baseline),
            _sample_rates(core),
            ", ".join(sample["expected_terms"]),
            ", ".join(baseline["matched_terms_normalized"]) if baseline else None,
            ", ".join(core["matched_terms_normalized"]) if core else None,
            ", ".join(sample["regression_flags"]),
        ]
        lines.append("| " + " | ".join(_markdown_cell(value) for value in values) + " |")
    lines.extend(["", "## Interesting failures and regressions", ""])
    by_id = {sample["utterance_id"]: sample for sample in report["samples"]}
    for sample_id in report["interesting_failures"]:
        sample = by_id[sample_id]
        baseline = sample["baseline"]
        core = sample["core"]
        flags = ", ".join(sample["regression_flags"]) or "term miss"
        lines.append(
            f"- **{sample_id}** ({sample['language']}): "
            f"baseline={_markdown_cell(baseline['hypothesis'] if baseline else None)}; "
            f"core={_markdown_cell(core['hypothesis'] if core else None)}; flags={flags}"
        )
    if not report["interesting_failures"]:
        lines.append("- None observed in the available run(s).")
    lines.extend(
        [
            "",
            "Decision and term recommendations are measurement-based only. A single-mode "
            "run is not evaluated for promotion. Inspect ordinary-word substitutions and "
            "naturalness manually alongside the flags; no glossary is enabled automatically.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    report: dict, output_dir: Path, *, overwrite: bool = False
) -> tuple[Path, Path, Path]:
    paths = output_paths(output_dir)
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Benchmark output exists; choose a new directory or --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths[0].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = (
        "language",
        "utterance_id",
        "category",
        "reference",
        "baseline_transcript",
        "core_transcript",
        "baseline_wer",
        "baseline_cer",
        "core_wer",
        "core_cer",
        "expected_terms",
        "baseline_matched_terms",
        "core_matched_terms",
        "regression_flags",
    )
    with paths[1].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for sample in report["samples"]:
            baseline, core = sample["baseline"], sample["core"]
            writer.writerow(
                {
                    "language": sample["language"],
                    "utterance_id": sample["utterance_id"],
                    "category": sample["category"],
                    "reference": sample["reference"],
                    "baseline_transcript": baseline["hypothesis"] if baseline else "",
                    "core_transcript": core["hypothesis"] if core else "",
                    "baseline_wer": baseline["wer"]["rate"] if baseline else "",
                    "baseline_cer": baseline["cer"]["rate"] if baseline else "",
                    "core_wer": core["wer"]["rate"] if core else "",
                    "core_cer": core["cer"]["rate"] if core else "",
                    "expected_terms": "; ".join(sample["expected_terms"]),
                    "baseline_matched_terms": "; ".join(baseline["matched_terms_normalized"])
                    if baseline
                    else "",
                    "core_matched_terms": "; ".join(core["matched_terms_normalized"])
                    if core
                    else "",
                    "regression_flags": "; ".join(sample["regression_flags"]),
                }
            )
    paths[2].write_text(format_report(report), encoding="utf-8")
    return paths


def output_paths(output_dir: Path) -> tuple[Path, Path, Path]:
    return (
        output_dir / f"{OUTPUT_STEM}.json",
        output_dir / f"{OUTPUT_STEM}.csv",
        output_dir / f"{OUTPUT_STEM}_report.md",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Isolated EN/RU domain terminology STT benchmark.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--language", required=True, choices=("en", "ru", "all"))
    parser.add_argument("--profile", required=True, choices=("local_hq", "cuda", "cuda_ru"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("baseline", "core", "both"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    cases = tuple(
        case
        for case in load_manifest(args.manifest)
        if args.language == "all" or case.language == args.language
    )
    if not cases:
        parser.error("No cases for the selected language.")
    modes = MODES if args.mode == "both" else (args.mode,)
    languages = sorted({case.language for case in cases})
    configs = {
        (language, mode): benchmark_config(language, args.profile, mode)
        for language in languages
        for mode in modes
    }
    missing = [str(case.audio_path) for case in cases if not case.audio_path.is_file()]
    if args.dry_run:
        counts = Counter((case.language, case.category) for case in cases)
        print(
            json.dumps(
                {
                    "sample_count": len(cases),
                    "counts": {
                        f"{language}_{category}": count
                        for (language, category), count in sorted(counts.items())
                    },
                    "core_hotwords": core_hotwords(),
                    "baseline_hotwords": None,
                    "configs": {
                        f"{language}_{mode}": asdict(config)
                        for (language, mode), config in configs.items()
                    },
                    "missing_wavs": missing,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if missing:
        raise ValueError(f"Record the missing WAVs before inference: {missing}")
    for case in cases:
        validate_wav(case.audio_path, case.id)
    planned_paths = output_paths(args.output_dir)
    if not args.overwrite and any(path.exists() for path in planned_paths):
        raise FileExistsError("Benchmark output exists; choose a new directory or --overwrite.")
    observations = {}
    run_configs = {}
    for language in languages:
        language_cases = [case for case in cases if case.language == language]
        corpus = _corpus(language_cases, args.manifest)
        for mode in modes:
            config = configs[language, mode]
            result = STTBenchmarkRunner(config).run(corpus)
            observations[language, mode] = {
                sample["sample_id"]: (sample["hypothesis"], sample["rtf"])
                for sample in result["samples"]
            }
            run_configs[f"{language}_{mode}"] = result["config"]
    report = build_report(cases, observations, manifest=args.manifest, profile=args.profile)
    report["run_configs"] = run_configs
    paths = write_outputs(report, args.output_dir, overwrite=args.overwrite)
    print("\n".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
