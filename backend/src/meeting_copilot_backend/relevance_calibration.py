"""Offline live-style relevance calibration. Never imports the production gate or database."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from meeting_copilot_backend.embedding_profiles import E5_PROFILE
from meeting_copilot_backend.relevance_benchmark import (
    MODEL_ID,
    SCORE_SEMANTICS,
    CPUScorer,
    Scorer,
    distribution,
    pair_metrics,
    threshold_metrics,
)
from meeting_copilot_backend.retrieval_benchmark import load_manifest
from meeting_copilot_backend.retrieval_comparison import (
    BenchmarkEncoder,
    CorpusDocument,
    Encoder,
    EncodingPolicy,
    load_corpus,
    normalized_vectors,
)

THRESHOLDS = [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
OBSERVED_QUERY = "Нам нужно понять как запускать миграции отдельно от приложения."
OBSERVATION = {
    "query": OBSERVED_QUERY,
    "candidate_count": 5,
    "accepted_count": 0,
    "rejected_count": 5,
    "threshold": 0.0,
    "min_score": -8.3793,
    "max_score": -0.1922,
    "max_score_document": None,
    "first_relevance_operation_ms_approx": 1746,
    "source": "external manual live observation, not measured by this harness",
}


class CalibrationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query_id: str = Field(min_length=1)
    language: Literal["en", "ru"]
    query: str = Field(min_length=1)
    expected_document: str | None


def load_cases(path: Path) -> list[CalibrationCase]:
    cases = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = CalibrationCase.model_validate_json(line)
            if not case.query.strip() or not case.query_id.strip():
                raise ValueError("Query and ID must not be whitespace.")
            if case.expected_document is not None and (
                not case.expected_document
                or Path(case.expected_document).name != case.expected_document
            ):
                raise ValueError("Expected document must be a filename or null.")
            key = (case.query_id, case.language)
            if key in seen:
                raise ValueError("Duplicate query ID/language.")
            seen.add(key)
            cases.append(case)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not cases:
        raise ValueError("Calibration manifest is empty.")
    by_id = {}
    for case in cases:
        by_id.setdefault(case.query_id, []).append(case)
    if any(
        {case.language for case in group} != {"en", "ru"}
        or len({case.expected_document for case in group}) != 1
        for group in by_id.values()
    ):
        raise ValueError("Each semantic case needs EN/RU entries with the same expected document.")
    return cases


def rank_cases(cases: list[CalibrationCase], documents: list[CorpusDocument], encoder: Encoder):
    vectors = normalized_vectors(
        encoder.encode([E5_PROFILE.document_prefix + doc.text for doc in documents]), len(documents)
    )
    ranked = []
    for case in cases:
        query = normalized_vectors(encoder.encode([E5_PROFILE.query_prefix + case.query]), 1)
        if query.shape[1] != vectors.shape[1]:
            raise ValueError("E5 query/document dimension mismatch.")
        scores = np.clip(vectors @ query[0], -1, 1)
        ranked.append(
            sorted(
                [
                    {"filename": doc.filename, "similarity": float(score)}
                    for doc, score in zip(documents, scores, strict=True)
                ],
                key=lambda row: (-row["similarity"], row["filename"]),
            )
        )
    return ranked


def describe_query(case: CalibrationCase, ranking: list[dict], scores: list[float]) -> dict:
    if len(ranking) < 5 or len(scores) != 5 or not all(math.isfinite(score) for score in scores):
        raise ValueError(
            "Each calibration query requires exactly five finite cross-encoder scores."
        )
    candidates = [
        {
            "candidate_rank": index,
            **candidate,
            "relevance_score": float(score),
            "relevant": candidate["filename"] == case.expected_document,
            "kind": "positive"
            if candidate["filename"] == case.expected_document
            else "hard_negative"
            if case.expected_document
            else "no_answer",
        }
        for index, (candidate, score) in enumerate(zip(ranking[:5], scores, strict=True), 1)
    ]
    full_rank = next(
        (
            index
            for index, row in enumerate(ranking, 1)
            if row["filename"] == case.expected_document
        ),
        None,
    )
    expected = next((row for row in candidates if row["relevant"]), None)
    highest = max(candidates, key=lambda row: row["relevance_score"])
    return {
        **case.model_dump(),
        "candidates": candidates,
        "expected_e5_rank": full_rank,
        "expected_in_top5": expected is not None if case.expected_document else None,
        "expected_score": expected["relevance_score"] if expected else None,
        "expected_passes_zero": expected["relevance_score"] >= 0 if expected else None,
        "highest_score": highest["relevance_score"],
        "highest_document": highest["filename"],
        "highest_is_expected": highest["filename"] == case.expected_document
        if case.expected_document
        else None,
        "no_answer_false_accept_at_zero": highest["relevance_score"] >= 0
        if case.expected_document is None
        else None,
    }


def candidate_pairs(queries: list[dict]) -> list[dict]:
    return [
        {
            "query_id": query["query_id"],
            "language": query["language"],
            "query": query["query"],
            **row,
            "score": row["relevance_score"],
        }
        for query in queries
        for row in query["candidates"]
    ]


def query_decisions(queries: list[dict]) -> list[dict]:
    # Missing expected documents stay false negatives at EVERY finite threshold.
    return [
        {
            "relevant": bool(row["expected_document"]),
            "score": row["expected_score"]
            if row["expected_score"] is not None
            else -math.inf
            if row["expected_document"]
            else row["highest_score"],
            "language": row["language"],
        }
        for row in queries
    ]


def split_metrics(queries: list[dict], thresholds: list[float]) -> dict:
    pairs = candidate_pairs(queries)
    result = {}
    for language in ("overall", "en", "ru"):
        selected = (
            queries
            if language == "overall"
            else [row for row in queries if row["language"] == language]
        )
        pair_rows = (
            pairs
            if language == "overall"
            else [row for row in pairs if row["language"] == language]
        )
        decisions = query_decisions(selected)
        result[language] = {
            "candidate_pairs": pair_metrics(pair_rows, thresholds),
            "retrieval_aware_queries": [
                threshold_metrics(decisions, threshold) for threshold in thresholds
            ],
            "missing_expected_count": sum(
                row["expected_document"] is not None and not row["expected_in_top5"]
                for row in selected
            ),
        }
    return result


def compare_clean(queries: list[dict], clean: dict, thresholds: list[float]) -> dict:
    pairs = candidate_pairs(queries)
    result = {}
    for language in ("en", "ru"):
        old = [row for row in clean["pairs"] if row["language"] == language]
        new = [row for row in pairs if row["language"] == language]
        clean_metrics, live_metrics = pair_metrics(old, thresholds), pair_metrics(new, thresholds)
        shifts = {}
        for name in ("positive", "negative", "hard_negative", "no_answer"):
            before, after = clean_metrics[name]["mean"], live_metrics[name]["mean"]
            shifts[f"{name}_mean_delta"] = (
                after - before if before is not None and after is not None else None
            )
        matched = []
        for row in queries:
            if row["language"] != language or row["expected_document"] is None:
                continue
            previous = [
                pair
                for pair in old
                if pair["relevant"] and pair["document"] == row["expected_document"]
            ]
            if len(previous) != 1:
                raise ValueError("Clean benchmark must contain one positive per document/language.")
            baseline = previous[0]
            matched.append(
                {
                    "query_id": row["query_id"],
                    "live_query": row["query"],
                    "clean_query": baseline["query"],
                    "document": row["expected_document"],
                    "clean_score": baseline["score"],
                    "live_score": row["expected_score"],
                    "delta": row["expected_score"] - baseline["score"]
                    if row["expected_score"] is not None
                    else None,
                }
            )
        zero_before = threshold_metrics(old, 0)
        zero_after = threshold_metrics(new, 0)
        result[language] = {
            "clean": clean_metrics,
            "live_style": live_metrics,
            "distribution_shifts": shifts,
            "matched_topic_positives": matched,
            "clean_zero": zero_before,
            "live_zero": zero_after,
            "clean_meets_previous_policy": zero_before["precision"] == 1
            and (zero_before["recall"] or 0) >= 0.9,
            "live_meets_previous_pair_policy": zero_after["precision"] == 1
            and (zero_after["recall"] or 0) >= 0.9,
        }
    return result


def compare_observation(queries: list[dict], tolerance: float) -> dict:
    exact = [row for row in queries if row["language"] == "ru" and row["query"] == OBSERVED_QUERY]
    if len(exact) != 1:
        raise ValueError("Include exactly one Russian exact live-observation query.")
    isolated = exact[0]
    delta = isolated["highest_score"] - OBSERVATION["max_score"]
    minimum = min(row["relevance_score"] for row in isolated["candidates"])
    return {
        "external_observation": OBSERVATION,
        "isolated_max_score": isolated["highest_score"],
        "isolated_min_score": minimum,
        "isolated_max_document": isolated["highest_document"],
        "isolated_expected_score": isolated["expected_score"],
        "max_score_delta": delta,
        "min_score_delta": minimum - OBSERVATION["min_score"],
        "material_difference_tolerance_logits": tolerance,
        "follow_up_input_investigation": abs(delta) > tolerance
        or abs(minimum - OBSERVATION["min_score"]) > tolerance,
        "caution": (
            "The live log does not identify its max-score candidate. Differences suggest "
            "checking exact rolling query, candidate text/corpus, model snapshot and runtime; "
            "they do not prove a query bug."
        ),
    }


def recommendation(metrics: dict, observation: dict, thresholds: list[float]) -> dict:
    def safe(threshold):
        for language in ("en", "ru"):
            pairs = next(
                point
                for point in metrics[language]["candidate_pairs"]["thresholds_report_only"]
                if point["threshold"] == threshold
            )
            queries = next(
                point
                for point in metrics[language]["retrieval_aware_queries"]
                if point["threshold"] == threshold
            )
            if (
                pairs["precision"] != 1
                or queries["recall"] is None
                or queries["recall"] < 0.9
                or queries["fpr"] != 0
            ):
                return False
        return True

    supported = [threshold for threshold in thresholds if safe(threshold)]
    zero = 0 in supported
    lower = [value for value in supported if value < 0]
    overall = metrics["overall"]["candidate_pairs"]
    minimum_positive = overall["positive"]["min"]
    negative_maxima = [
        overall[kind]["max"]
        for kind in ("no_answer", "hard_negative")
        if overall[kind]["max"] is not None
    ]
    margin = (
        minimum_positive - max(negative_maxima)
        if minimum_positive is not None and negative_maxima
        else None
    )
    if observation["follow_up_input_investigation"]:
        outcome = "live query construction needs fixing before threshold calibration"
    elif zero:
        outcome = "threshold 0.0 remains supported"
    elif lower:
        outcome = "lower threshold appears promising but needs real-KB validation"
    else:
        outcome = "no robust global threshold found"
    return {
        "outcome": outcome,
        "zero_meets_declared_policy": zero,
        "lower_thresholds_meeting_policy": lower,
        "global_thresholds_meeting_policy": supported,
        "score_separation": {
            "minimum_positive_expected_score_found": minimum_positive,
            "maximum_no_answer_candidate_score": overall["no_answer"]["max"],
            "maximum_hard_negative_score": overall["hard_negative"]["max"],
            "signed_separation_margin": margin,
            "clean_separation_observed": margin is not None
            and margin > 0
            and metrics["overall"]["missing_expected_count"] == 0,
        },
        "production_suitability": "promising on this corpus; real-KB validation still required"
        if supported
        else "not established for live-style gating under the declared policy",
        "policy": (
            "One common threshold: candidate-pair precision=1, retrieval-aware positive-query "
            "recall>=0.9 and no-answer-query FPR=0 in each language. "
            "Same-set exploration only; no automatic change."
        ),
    }


def run_experiment(
    cases,
    documents,
    encoder: Encoder,
    scorer: Scorer,
    clean: dict,
    thresholds: list[float],
    tolerance: float,
    load_ms: float,
) -> dict:
    rankings = rank_cases(cases, documents, encoder)
    texts = {doc.filename: doc.text for doc in documents}
    first_pairs = [(cases[0].query, texts[row["filename"]]) for row in rankings[0][:5]]
    started = perf_counter()
    first_scores = scorer.score(first_pairs)
    first_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    scorer.score(first_pairs)  # Explicit warmup, not included in the warm Top-5 distribution.
    warmup_ms = (perf_counter() - started) * 1000
    queries = []
    for case, ranking in zip(cases, rankings, strict=True):
        started = perf_counter()
        scores = scorer.score([(case.query, texts[row["filename"]]) for row in ranking[:5]])
        elapsed = (perf_counter() - started) * 1000
        queries.append({**describe_query(case, ranking, scores), "top5_batch_ms": elapsed})
    metrics = split_metrics(queries, thresholds)
    observation = compare_observation(queries, tolerance)
    warm = distribution([row["top5_batch_ms"] for row in queries])
    return {
        "queries": queries,
        "threshold_analysis": metrics,
        "clean_vs_live": compare_clean(queries, clean, thresholds),
        "exact_live_query_comparison": observation,
        "latency": {
            "model_load_ms": load_ms,
            "first_top5_ms": first_ms,
            "first_top5_query": cases[0].model_dump(),
            "first_top5_documents": [row["filename"] for row in rankings[0][:5]],
            "first_top5_scores": first_scores,
            "warmup_top5_ms": warmup_ms,
            "warm_top5_ms": warm,
            "load_plus_first_ms_estimate": load_ms + first_ms,
            "first_over_warm_median": first_ms / warm["median"] if warm["median"] else None,
            "cold_operation_over_warm_median": (load_ms + first_ms) / warm["median"]
            if warm["median"]
            else None,
            "external_first_operation_ms_approx": 1746,
            "substantial_slowdown_ratio_reference": 2.0,
            "first_predict_substantially_slower": first_ms >= 2 * warm["median"]
            if warm["median"]
            else None,
            "load_plus_first_substantially_slower": load_ms + first_ms >= 2 * warm["median"]
            if warm["median"]
            else None,
            "note": (
                "Production operation includes lazy load/queueing; isolated first predict "
                "excludes construction. Compare both timings, not only predict."
            ),
        },
        "recommendation": recommendation(metrics, observation, thresholds),
    }


def report_markdown(report: dict) -> str:
    lines = [
        "# Live-style relevance calibration",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(report["configuration"], indent=2),
        "```",
        "",
        "## Dataset composition",
        "",
        "12 live-style positives / 12 no-answer queries; 5 candidate pairs per query.",
        "Missing expected documents are retrieval misses, not silently omitted successes.",
    ]
    for language in ("ru", "en"):
        lines.extend(
            [
                "",
                f"## {language.upper()} live-style positives",
                "",
                "| ID | Exact query | Expected | E5 rank | Score | Passes 0 | Highest |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for row in report["queries"]:
            if row["language"] == language and row["expected_document"]:
                lines.append(
                    f"| {row['query_id']} | {row['query']} | {row['expected_document']} | "
                    f"{row['expected_e5_rank']} | {row['expected_score']} | "
                    f"{row['expected_passes_zero']} | {row['highest_document']} |"
                )
    for title, data in [
        ("No-answer cases", [row for row in report["queries"] if row["expected_document"] is None]),
        ("Every Top-5 candidate (E5 order, no reranking)", report["queries"]),
        (
            "Threshold tradeoffs (logits, not probabilities; report only)",
            report["threshold_analysis"],
        ),
        ("Clean vs live-style (never pooled)", report["clean_vs_live"]),
        (
            "Exact live-query comparison / external observation",
            report["exact_live_query_comparison"],
        ),
        ("CPU Top-5 latency", report["latency"]),
        ("Recommendation", report["recommendation"]),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "```json",
                json.dumps(data, ensure_ascii=False, indent=2),
                "```",
            ]
        )
    lines.append(
        "Clean and live datasets differ in topics, balance and candidate depth "
        "(clean negatives Top-3, live Top-5). Matched-topic positive deltas help "
        "distinguish topic mix. All threshold findings require real-KB/held-out "
        "validation; production remains unchanged."
    )
    return "\n".join(lines) + "\n"


def save_report(report: dict, directory: Path) -> None:
    names = [
        "live_relevance_results.json",
        "live_relevance_results.csv",
        "live_relevance_report.md",
    ]
    if any((directory / name).exists() for name in names):
        raise FileExistsError("Calibration outputs exist; choose another directory.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / names[0]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = [
        {**{key: value for key, value in query.items() if key != "candidates"}, **candidate}
        for query in report["queries"]
        for candidate in query["candidates"]
    ]
    with (directory / names[1]).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / names[2]).write_text(report_markdown(report), encoding="utf-8")


def load_inputs(manifest: Path, corpus: Path, source_manifest: Path, clean_path: Path):
    cases = load_cases(manifest)
    documents = load_corpus(corpus, load_manifest(source_manifest))
    known = {doc.filename for doc in documents}
    if any(
        case.expected_document is not None and case.expected_document not in known for case in cases
    ):
        raise ValueError("Unknown expected ORION document.")
    clean = json.loads(clean_path.read_text(encoding="utf-8"))
    config = clean["configuration"]
    if (
        config["model"] != MODEL_ID
        or config["device"] != "cpu"
        or config["score_semantics"] != SCORE_SEMANTICS
    ):
        raise ValueError(
            "Previous benchmark must use the same CPU cross-encoder/raw-logit semantics."
        )
    if config["corpus"] != [{"filename": doc.filename, "sha256": doc.sha256} for doc in documents]:
        raise ValueError("Clean benchmark and live calibration corpus hashes differ.")
    for pair in clean["pairs"]:
        if (
            pair["document"] not in known
            or pair["language"] not in {"en", "ru"}
            or not math.isfinite(pair["score"])
        ):
            raise ValueError("Invalid pair in clean benchmark.")
    # Validate that the external query is present without presuming a candidate score.
    if sum(case.language == "ru" and case.query == OBSERVED_QUERY for case in cases) != 1:
        raise ValueError("Include the exact Russian live-observation query once.")
    return cases, documents, clean


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/relevance_calibration/manifest.jsonl")
    )
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("data/retrieval_benchmark/manifest.jsonl")
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=Path("../docs/orion_retrieval_kb_12_files")
    )
    parser.add_argument(
        "--clean-results",
        type=Path,
        default=Path("data/relevance_benchmark/results/cross_encoder_results.json"),
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--e5-model-path", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/relevance_calibration/results")
    )
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    parser.add_argument("--live-score-tolerance", type=float, default=0.1)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        not all(math.isfinite(value) for value in args.thresholds)
        or 0.0 not in args.thresholds
        or not math.isfinite(args.live_score_tolerance)
        or args.live_score_tolerance < 0
    ):
        parser.error("Use finite thresholds including 0.0, and a nonnegative finite tolerance.")
    cases, documents, clean = load_inputs(
        args.manifest, args.corpus_dir, args.source_manifest, args.clean_results
    )
    if args.dry_run:
        print(
            f"Validated {len(cases)} live-style EN/RU queries, {len(documents)} ORION "
            "documents, and clean-result provenance; no model loaded."
        )
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Output directory is nonempty; choose a new directory.")
    policy = EncodingPolicy(
        E5_PROFILE.model_id, E5_PROFILE.query_prefix, E5_PROFILE.document_prefix
    )
    encoder = BenchmarkEncoder(policy, args.e5_model_path, args.allow_download)
    scorer = CPUScorer(args.model_path, args.allow_download)
    report = run_experiment(
        cases,
        documents,
        encoder,
        scorer,
        clean,
        args.thresholds,
        args.live_score_tolerance,
        scorer.metadata["load_ms"],
    )
    report["configuration"] = {
        **scorer.metadata,
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "e5_model": policy.model_id,
        "e5_source": str(args.e5_model_path) if args.e5_model_path else "model-id/cache",
        "query_prefix": policy.query_prefix,
        "document_prefix": policy.document_prefix,
        "candidate_k": 5,
        "max_context_reference": 3,
        "reference_threshold": 0.0,
        "cross_encoder_input_prompt": "",
        "clean_configuration": clean["configuration"],
        "thresholds_report_only": args.thresholds,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "clean_results_sha256": hashlib.sha256(args.clean_results.read_bytes()).hexdigest(),
        "corpus": [{"filename": doc.filename, "sha256": doc.sha256} for doc in documents],
        "runtime_versions": {
            name: version(name) for name in ("sentence-transformers", "torch", "transformers")
        },
    }
    save_report(report, args.output_dir)
    print(report_markdown(report))


if __name__ == "__main__":
    main()
