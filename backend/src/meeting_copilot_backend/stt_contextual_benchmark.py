"""M21A evaluation-only Python vocabulary and same-WAV replay over the STT runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Mapping, Sequence

from meeting_copilot_backend.stt_benchmark import (
    BenchmarkCorpus,
    BenchmarkSample,
    STTBenchmarkConfig,
    STTBenchmarkRunner,
    character_error_counts,
    percentile,
    validate_wav,
    word_error_counts,
)
from meeting_copilot_backend.stt_terminology import CORE_GLOSSARY
from meeting_copilot_backend.stt_terminology_benchmark import (
    exact_term_match,
    normalized_tokens,
    possible_ru_to_en_translation,
)
from meeting_copilot_backend.transcription import TranscriptionConfig

PYTHON_GLOSSARY = (
    "Python",
    "CPython",
    "AsyncIO",
    "GIL",
    "coroutine",
    "awaitable",
    "TaskGroup",
    "ExceptionGroup",
    "contextvars",
    "subinterpreter",
    "free-threaded",
    "PyPy",
)
MODES = ("baseline", "core", "core_python")
PROFILES = {"en": "cuda", "ru": "cuda_ru"}
CATEGORIES = {
    "isolated",
    "python_sentence",
    "hard_negative",
    "ordinary_control",
    "technical_control",
    "ru_python",
    "ru_control",
}
CONTROL_CATEGORIES = {"hard_negative", "ordinary_control", "technical_control", "ru_control"}
_UNSET = object()


@dataclass(frozen=True)
class ContextualCase:
    id: str
    audio_path: Path
    language: str
    category: str
    reference: str
    expected_terms: tuple[str, ...]


def compose_glossary(*groups: Sequence[str]) -> tuple[str, ...]:
    """Normalize whitespace and deduplicate in first-seen order, without KB access."""
    terms: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for group in groups:
        for raw in group:
            term = " ".join(raw.split())
            if not term:
                continue
            key = tuple(normalized_tokens(term))
            if key and key not in seen:
                seen.add(key)
                terms.append(term)
    return tuple(terms)


GLOSSARY_UNIVERSE = compose_glossary(CORE_GLOSSARY, PYTHON_GLOSSARY)


def resolve_hotwords(mode: str, *, explicit: str | object = _UNSET) -> str | None:
    if mode not in MODES:
        raise ValueError(f"Unknown glossary mode: {mode}")
    if explicit is not _UNSET:
        if not isinstance(explicit, str):
            raise TypeError("Explicit hotwords must be a string.")
        return explicit.strip() or None
    if mode == "baseline":
        return None
    terms = CORE_GLOSSARY if mode == "core" else GLOSSARY_UNIVERSE
    return " ".join(terms)


def benchmark_config(language: str, mode: str) -> STTBenchmarkConfig:
    if language not in PROFILES:
        raise ValueError(f"Unsupported language: {language}")
    hotwords = resolve_hotwords(mode)
    live = TranscriptionConfig.from_environment(
        {"STT_PROFILE": PROFILES[language], "STT_HOTWORDS": hotwords or ""}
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


def load_manifest(path: Path) -> tuple[ContextualCase, ...]:
    manifest = path.expanduser().resolve()
    root = manifest.parent
    cases: list[ContextualCase] = []
    seen: set[str] = set()
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Manifest line {number}: invalid JSON.") from error
        if not isinstance(row, dict) or set(row) != {
            "id",
            "audio",
            "language",
            "category",
            "reference",
            "expected_terms",
        }:
            raise ValueError(f"Manifest line {number}: invalid fields.")
        sample_id = row["id"]
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"Manifest line {number}: invalid or duplicate ID.")
        if row["language"] not in PROFILES or row["category"] not in CATEGORIES:
            raise ValueError(f"Manifest line {number}: invalid language or category.")
        reference = row["reference"]
        expected = row["expected_terms"]
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"Manifest line {number}: empty reference.")
        if not isinstance(expected, list) or not all(isinstance(term, str) for term in expected):
            raise ValueError(f"Manifest line {number}: invalid expected terms.")
        actual = {term for term in PYTHON_GLOSSARY if contains_term(reference, term)}
        if set(expected) != actual or len(expected) != len(set(expected)):
            raise ValueError(f"Manifest line {number}: expected terms disagree with reference.")
        if row["category"] in CONTROL_CATEGORIES and expected:
            raise ValueError(f"Manifest line {number}: controls cannot contain glossary terms.")
        if row["category"] not in CONTROL_CATEGORIES and not expected:
            raise ValueError(f"Manifest line {number}: target case needs a glossary term.")
        audio = row["audio"]
        if not isinstance(audio, str) or Path(audio).suffix.casefold() != ".wav":
            raise ValueError(f"Manifest line {number}: invalid WAV path.")
        audio_path = (root / audio).resolve()
        if not audio_path.is_relative_to(root):
            raise ValueError(f"Manifest line {number}: WAV path escapes corpus.")
        for term in expected:
            exact_term_match(reference, reference, term)
        cases.append(
            ContextualCase(
                sample_id, audio_path, row["language"], row["category"], reference, tuple(expected)
            )
        )
        seen.add(sample_id)
    if not cases:
        raise ValueError("Manifest has no cases.")
    return tuple(cases)


def contains_term(text: str, term: str) -> bool:
    words, target = normalized_tokens(text), normalized_tokens(term)
    return bool(target) and any(words[i : i + len(target)] == target for i in range(len(words)))


def _unexpected_kind(reference: str, hypothesis: str, term: str) -> str:
    """Classify a new glossary token within a replace or insert edit span."""
    reference_words = normalized_tokens(reference)
    hypothesis_words = normalized_tokens(hypothesis)
    target = normalized_tokens(term)
    for tag, _, _, start, end in SequenceMatcher(
        None, reference_words, hypothesis_words, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        changed = hypothesis_words[start:end]
        if any(changed[i : i + len(target)] == target for i in range(len(changed))):
            return "substitution" if tag == "replace" else "insertion"
    return "unclassified"


def score_case(case: ContextualCase, hypothesis: str) -> dict:
    expected = [
        {
            "term": term,
            "exact": exact_term_match(case.reference, hypothesis, term),
            "normalized": contains_term(hypothesis, term),
        }
        for term in case.expected_terms
    ]
    unexpected = [
        {"term": term, "kind": _unexpected_kind(case.reference, hypothesis, term)}
        for term in GLOSSARY_UNIVERSE
        if not contains_term(case.reference, term) and contains_term(hypothesis, term)
    ]
    wer = word_error_counts(case.reference, hypothesis)
    cer = character_error_counts(case.reference, hypothesis)
    return {
        "terms": expected,
        "unexpected_terms": unexpected,
        "wer": asdict(wer) | {"rate": wer.rate},
        "cer": asdict(cer) | {"rate": cer.rate},
        "possible_ru_to_en_translation": possible_ru_to_en_translation(case, hypothesis),
    }


def _aggregate(rows: Sequence[dict], cases: Sequence[ContextualCase]) -> dict:
    def rate(key: str) -> float | None:
        units = sum(row[key]["reference_units"] for row in rows)
        errors = sum(
            sum(row[key][part] for part in ("substitutions", "deletions", "insertions"))
            for row in rows
        )
        return errors / units if units else None

    terms = [term for row in rows for term in row["terms"]]
    rtfs = [row["rtf"] for row in rows]
    latencies = [row["transcription_ms"] for row in rows]
    controls = [
        row for row, case in zip(rows, cases, strict=True) if case.category in CONTROL_CATEGORIES
    ]
    return {
        "clips": len(rows),
        "wer": rate("wer"),
        "cer": rate("cer"),
        "target_exact_recall": sum(term["exact"] for term in terms) / len(terms) if terms else None,
        "target_normalized_recall": sum(term["normalized"] for term in terms) / len(terms)
        if terms
        else None,
        "target_occurrences": len(terms),
        "unexpected_glossary_terms": sum(len(row["unexpected_terms"]) for row in rows),
        "control_hallucinated_terms": sum(len(row["unexpected_terms"]) for row in controls),
        "normal_word_substitutions": sum(
            item["kind"] == "substitution" for row in rows for item in row["unexpected_terms"]
        ),
        "ru_translation_flags": sum(row["possible_ru_to_en_translation"] for row in rows),
        "median_rtf": statistics.median(rtfs) if rtfs else None,
        "p95_rtf": percentile(rtfs, 0.95),
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": percentile(latencies, 0.95),
        "per_term": {
            term: {
                "expected": sum(term == item["term"] for item in terms),
                "exact": sum(term == item["term"] and item["exact"] for item in terms),
                "normalized": sum(term == item["term"] and item["normalized"] for item in terms),
                "exact_recall": (
                    sum(term == item["term"] and item["exact"] for item in terms)
                    / sum(term == item["term"] for item in terms)
                    if any(term == item["term"] for item in terms)
                    else None
                ),
                "normalized_recall": (
                    sum(term == item["term"] and item["normalized"] for item in terms)
                    / sum(term == item["term"] for item in terms)
                    if any(term == item["term"] for item in terms)
                    else None
                ),
            }
            for term in PYTHON_GLOSSARY
        },
        "categories": dict(sorted(Counter(case.category for case in cases).items())),
    }


def _decision(
    overall: Mapping[str, dict], by_language: Mapping[str, dict], by_category: Mapping[str, dict]
) -> str:
    if any(mode not in overall for mode in MODES) or not {"en", "ru"}.issubset(by_language):
        return "NOT_EVALUATED"
    core, candidate = overall["core"], overall["core_python"]
    gain = (candidate["target_normalized_recall"] or 0) - (core["target_normalized_recall"] or 0)
    new_bias = candidate["unexpected_glossary_terms"] > core["unexpected_glossary_terms"]
    ru_regression = (
        "ru" in by_language
        and by_language["ru"]["core_python"]["ru_translation_flags"]
        > by_language["ru"]["core"]["ru_translation_flags"]
    )
    control_regression = any(
        (by_category[category]["core_python"]["wer"] or 0)
        - (by_category[category]["core"]["wer"] or 0)
        >= 0.05
        for category in CONTROL_CATEGORIES
        if category in by_category
    )
    language_loss = any(
        (modes["core_python"]["target_normalized_recall"] or 0)
        < (modes["core"]["target_normalized_recall"] or 0)
        for modes in by_language.values()
    )
    if new_bias or ru_regression or control_regression or language_loss or gain < 0.05:
        return "NO_GO"
    small_control_change = any(
        (by_category[category]["core_python"]["wer"] or 0)
        > (by_category[category]["core"]["wer"] or 0)
        for category in CONTROL_CATEGORIES
        if category in by_category
    )
    return "STRONG_WIN" if gain >= 0.10 and not small_control_change else "MIXED"


def build_report(
    cases: Sequence[ContextualCase], runs: Mapping[tuple[str, str], dict], manifest: Path
) -> dict:
    by_id = {case.id: case for case in cases}
    samples = []
    for (language, mode), run in runs.items():
        for sample in run["samples"]:
            case = by_id[sample["sample_id"]]
            samples.append(
                {
                    "mode": mode,
                    "language": language,
                    "category": case.category,
                    **sample,
                    **score_case(case, sample["hypothesis"]),
                }
            )

    def summarize(subset: Sequence[dict]) -> dict:
        return _aggregate(subset, [by_id[row["sample_id"]] for row in subset])

    overall = {
        mode: summarize([row for row in samples if row["mode"] == mode])
        for mode in MODES
        if any(row["mode"] == mode for row in samples)
    }
    by_language = {
        language: {
            mode: summarize(
                [row for row in samples if row["language"] == language and row["mode"] == mode]
            )
            for mode in MODES
            if any(row["language"] == language and row["mode"] == mode for row in samples)
        }
        for language in sorted({case.language for case in cases})
    }
    by_category = {
        category: {
            mode: summarize(
                [row for row in samples if row["category"] == category and row["mode"] == mode]
            )
            for mode in MODES
            if any(row["category"] == category and row["mode"] == mode for row in samples)
        }
        for category in sorted({case.category for case in cases})
    }
    return {
        "manifest": str(manifest.resolve()),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "python_glossary": list(PYTHON_GLOSSARY),
        "core_glossary": list(CORE_GLOSSARY),
        "configurations": {
            f"{language}_{mode}": run["config"] for (language, mode), run in runs.items()
        },
        "sample_count": len(cases),
        "wav_sha256": {
            case.id: hashlib.sha256(case.audio_path.read_bytes()).hexdigest()
            for case in cases
            if case.audio_path.is_file()
        },
        "samples": samples,
        "overall": overall,
        "by_language": by_language,
        "by_category": by_category,
        "decision": _decision(overall, by_language, by_category),
    }


def _corpus(cases: Sequence[ContextualCase], manifest: Path) -> BenchmarkCorpus:
    return BenchmarkCorpus(
        manifest,
        manifest.parent,
        tuple(
            BenchmarkSample(
                case.id,
                case.audio_path,
                "microphone",
                case.category,
                case.reference,
                True,
                True,
                technical_terms=case.expected_terms,
            )
            for case in cases
        ),
    )


def replay_plan(
    cases: Sequence[ContextualCase],
    target_ids: Sequence[str],
    context_ids: Sequence[str],
    repeats: int = 3,
) -> tuple[tuple[str, ContextualCase], ...]:
    by_id = {case.id: case for case in cases}
    if repeats < 2 or not target_ids or len(context_ids) < 2:
        raise ValueError("Replay needs targets, at least two context clips, and two repeats.")
    if any(sample_id not in by_id for sample_id in (*target_ids, *context_ids)):
        raise ValueError("Replay ID is absent from the manifest.")
    language = by_id[target_ids[0]].language
    if any(by_id[sample_id].language != language for sample_id in (*target_ids, *context_ids)):
        raise ValueError("Replay clips must have one language.")
    return tuple(
        [("fresh", by_id[sample_id]) for sample_id in target_ids]
        + [("repeat_before", by_id[sample_id]) for _ in range(repeats) for sample_id in target_ids]
        + [("context", by_id[sample_id]) for sample_id in context_ids]
        + [("repeat_after", by_id[sample_id]) for _ in range(repeats) for sample_id in target_ids]
    )


def build_replay_report(plan: Sequence[tuple[str, ContextualCase]], run: dict) -> dict:
    if len(plan) != len(run["samples"]):
        raise ValueError("Replay observations do not match the plan.")
    rows = [
        {
            "stage": stage,
            "sample_id": case.id,
            "wav_sha256": hashlib.sha256(case.audio_path.read_bytes()).hexdigest(),
            "reference": case.reference,
            "hypothesis": sample["hypothesis"],
            "normalized_hypothesis": sample["normalized_hypothesis"],
            "transcription_ms": sample["transcription_ms"],
            "rtf": sample["rtf"],
            "diagnostics": {
                key: sample[key] for key in ("no_speech_prob", "avg_logprob", "compression_ratio")
            },
            "model": sample["model"],
            "device": sample["device"],
            "compute_type": sample["compute_type"],
        }
        for (stage, case), sample in zip(plan, run["samples"], strict=True)
    ]
    by_target: dict[str, list[dict]] = {}
    for row in rows:
        if row["stage"] != "context":
            by_target.setdefault(row["sample_id"], []).append(row)
    changed = {
        sample_id: len({row["hypothesis"] for row in target_rows}) > 1
        for sample_id, target_rows in by_target.items()
    }
    stage_analysis = {}
    for sample_id, target_rows in by_target.items():
        before = {row["hypothesis"] for row in target_rows if row["stage"] != "repeat_after"}
        after = {row["hypothesis"] for row in target_rows if row["stage"] == "repeat_after"}
        stage_analysis[sample_id] = {
            "before_context_varies": len(before) > 1,
            "after_context_varies": len(after) > 1,
            "post_context_shift": before != after,
            "identical_wav_hash": len({row["wav_sha256"] for row in target_rows}) == 1,
        }
    return {
        "process_id": os.getpid(),
        "config": run["config"],
        "runtime": run["runtime"],
        "model_load_ms": run["aggregate"]["model_load_ms"],
        "hotwords": run["config"]["hotwords"],
        "rows": rows,
        "hypothesis_varies_by_target": changed,
        "any_hypothesis_variation": any(changed.values()),
        "stage_analysis": stage_analysis,
    }


def _write_json(path: Path, report: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluation-only M21A contextual STT benchmark.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    benchmark = subcommands.add_parser("benchmark")
    benchmark.add_argument("--manifest", required=True, type=Path)
    benchmark.add_argument("--output", required=True, type=Path)
    benchmark.add_argument("--language", choices=("en", "ru", "all"), default="all")
    benchmark.add_argument("--mode", choices=(*MODES, "all"), default="all")
    benchmark.add_argument("--dry-run", action="store_true")
    benchmark.add_argument("--overwrite", action="store_true")
    replay = subcommands.add_parser("repeatability")
    replay.add_argument("--manifest", required=True, type=Path)
    replay.add_argument("--output", required=True, type=Path)
    replay.add_argument("--mode", choices=MODES, required=True)
    replay.add_argument("--target-id", action="append", required=True)
    replay.add_argument("--context-id", action="append", required=True)
    replay.add_argument("--repeats", type=int, default=3)
    replay.add_argument("--dry-run", action="store_true")
    replay.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    cases = load_manifest(manifest)
    if args.command == "benchmark":
        selected = [
            case for case in cases if args.language == "all" or case.language == args.language
        ]
        modes = MODES if args.mode == "all" else (args.mode,)
        configs = {
            (language, mode): benchmark_config(language, mode)
            for language in sorted({case.language for case in selected})
            for mode in modes
        }
        missing = sorted(str(case.audio_path) for case in selected if not case.audio_path.is_file())
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "clips": len(selected),
                        "categories": dict(Counter(case.category for case in selected)),
                        "python_glossary": PYTHON_GLOSSARY,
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
            raise ValueError(f"Record WAVs before inference: {missing}")
        if args.output.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists: {args.output}")
        for case in selected:
            validate_wav(case.audio_path, case.id)
        runs = {}
        for (language, mode), config in configs.items():
            language_cases = [case for case in selected if case.language == language]
            runs[language, mode] = STTBenchmarkRunner(config).run(_corpus(language_cases, manifest))
        report = build_report(selected, runs, manifest)
        _write_json(args.output, report, args.overwrite)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "decision": report["decision"],
                    "overall": report["overall"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    plan = replay_plan(cases, args.target_id, args.context_id, args.repeats)
    selected = [case for _, case in plan]
    config = benchmark_config(selected[0].language, args.mode)
    missing = sorted({str(case.audio_path) for case in selected if not case.audio_path.is_file()})
    if args.dry_run:
        print(
            json.dumps(
                {
                    "process_id": os.getpid(),
                    "config": asdict(config),
                    "plan": [(stage, case.id) for stage, case in plan],
                    "missing_wavs": missing,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if missing:
        raise ValueError(f"Record WAVs before replay: {missing}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}")
    for case in selected:
        validate_wav(case.audio_path, case.id)
    before_hashes = {
        case.id: hashlib.sha256(case.audio_path.read_bytes()).hexdigest() for case in selected
    }
    run = STTBenchmarkRunner(config).run(_corpus(selected, manifest))
    if any(
        hashlib.sha256(case.audio_path.read_bytes()).hexdigest() != before_hashes[case.id]
        for case in selected
    ):
        raise ValueError("Replay WAV changed during inference; results are invalid.")
    report = build_replay_report(plan, run)
    _write_json(args.output, report, args.overwrite)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "any_hypothesis_variation": report["any_hypothesis_variation"],
                "hypothesis_varies_by_target": report["hypothesis_varies_by_target"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
