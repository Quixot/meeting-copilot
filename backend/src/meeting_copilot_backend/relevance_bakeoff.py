"""Frozen-candidate CPU relevance bake-off. No retrieval, production configuration or DB writes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from meeting_copilot_backend.relevance_benchmark import (
    distribution,
    pair_metrics,
    threshold_metrics,
)
from meeting_copilot_backend.relevance_calibration import (
    CalibrationCase,
    candidate_pairs,
    describe_query,
    load_cases,
    query_decisions,
)
from meeting_copilot_backend.retrieval_benchmark import load_manifest
from meeting_copilot_backend.retrieval_comparison import load_corpus


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    cache_name: str
    max_length: int
    trust_remote_code: bool = False


MODELS = (
    ModelSpec("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "mmarco-mMiniLMv2-L12-H384-v1", 512),
    ModelSpec("BAAI/bge-reranker-v2-m3", "bge-reranker-v2-m3", 512),
    ModelSpec(
        "Alibaba-NLP/gte-multilingual-reranker-base", "gte-multilingual-reranker-base", 512, True
    ),
    ModelSpec("Horizon-Labs/multilingual-reranker-small", "multilingual-reranker-small", 384),
)
CRITICAL = (
    ("P01", "ru"),
    ("P03", "ru"),
    ("P04", "ru"),
    ("P05", "ru"),
    ("N01", "ru"),
    ("P04", "en"),
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen(path: Path, corpus: Path, manifest: Path, source_manifest: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    config = report["configuration"]
    if config["candidate_k"] != 5 or config["e5_model"] != "intfloat/multilingual-e5-small":
        raise ValueError("Expected a completed 13C E5 Top-5 result.")
    cases = load_cases(manifest)
    if len(cases) != 24 or digest(manifest) != config["manifest_sha256"]:
        raise ValueError("13C manifest count/hash mismatch.")
    documents = load_corpus(corpus, load_manifest(source_manifest))
    hashes = [{"filename": doc.filename, "sha256": doc.sha256} for doc in documents]
    if config["corpus"] != hashes:
        raise ValueError("Frozen 13C corpus filenames/hashes do not match local ORION sources.")
    queries = report["queries"]
    if len(queries) != len(cases):
        raise ValueError("Frozen query count differs from manifest.")
    texts = {doc.filename: doc.text for doc in documents}
    frozen = []
    for case, row in zip(cases, queries, strict=True):
        if any(row[key] != value for key, value in case.model_dump().items()):
            raise ValueError("Frozen query order/text/language/label differs from 13C manifest.")
        if case.expected_document is not None and case.expected_document not in texts:
            raise ValueError("Unknown expected document.")
        candidates = row["candidates"]
        if len(candidates) != 5 or len({item["filename"] for item in candidates}) != 5:
            raise ValueError("Every frozen query needs exactly five distinct candidates.")
        selected = []
        for rank, item in enumerate(candidates, 1):
            relevant = item["filename"] == case.expected_document
            kind = (
                "positive"
                if relevant
                else "hard_negative"
                if case.expected_document
                else "no_answer"
            )
            if (
                item["filename"] not in texts
                or item["candidate_rank"] != rank
                or item["relevant"] != relevant
                or item["kind"] != kind
                or not math.isfinite(item["similarity"])
            ):
                raise ValueError("Frozen candidate filename/rank/label/similarity mismatch.")
            selected.append({"filename": item["filename"], "similarity": item["similarity"]})
        found = next(
            (
                index
                for index, item in enumerate(selected, 1)
                if item["filename"] == case.expected_document
            ),
            None,
        )
        full_rank = row["expected_e5_rank"]
        if case.expected_document is not None:
            if type(full_rank) is not int or not 1 <= full_rank <= 12:
                raise ValueError("Missing/invalid frozen full expected rank.")
            if (found is not None and full_rank != found) or (found is None and full_rank <= 5):
                raise ValueError("Frozen expected rank contradicts candidate membership.")
        elif full_rank is not None:
            raise ValueError("No-answer queries cannot have an expected rank.")
        frozen.append({**case.model_dump(), "expected_e5_rank": full_rank, "candidates": selected})
    payload = {"queries": frozen, "corpus": hashes}
    return {
        "queries": frozen,
        "texts": texts,
        "identity": {
            "source_13c_sha256": digest(path),
            "manifest_sha256": digest(manifest),
            "input_sha256": hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
            "corpus": hashes,
            "query_count": len(frozen),
            "pair_count": len(frozen) * 5,
            "retrieval_ceiling": retrieval_ceiling(frozen),
        },
    }


def retrieval_ceiling(queries: list[dict]) -> dict:
    result = {}
    for language in ("en", "ru"):
        positives = [
            row for row in queries if row["language"] == language and row["expected_document"]
        ]
        misses = [
            row["query_id"]
            for row in positives
            if row["expected_document"] not in {item["filename"] for item in row["candidates"]}
        ]
        maximum = (len(positives) - len(misses)) / len(positives) if positives else None
        result[language] = {
            "positive_queries": len(positives),
            "retrieval_misses": misses,
            "maximum_retrieval_aware_recall": maximum,
            "recall_090_possible": maximum is not None and maximum >= 0.9,
        }
    return result


def normalize_scores(values, count: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape == (count, 1):
        array = array[:, 0]
    if array.ndim != 1 or len(array) != count or not np.isfinite(array).all():
        raise ValueError(
            "Model must return one finite raw score per pair; no softmax or label selection."
        )
    return array.tolist()


def rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


class ModelAdapter:
    def __init__(self, spec: ModelSpec, path: Path, threads: int, allow_gte_remote_code: bool):
        path = path.expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local snapshot for {spec.model_id}: {path}")
        if spec.trust_remote_code and not allow_gte_remote_code:
            raise ValueError("GTE custom code requires explicit --allow-gte-remote-code consent.")
        before = rss_bytes()
        started = perf_counter()
        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.model = CrossEncoder(
            str(path),
            device="cpu",
            local_files_only=True,
            trust_remote_code=spec.trust_remote_code,
            max_length=spec.max_length,
            activation_fn=torch.nn.Identity(),
            model_kwargs={"dtype": torch.float32},
        )
        if self.model.config.num_labels != 1:
            raise ValueError("Model does not expose a single relevance logit.")
        after = rss_bytes()
        self.metadata = {
            "model_id": spec.model_id,
            "resolved_local_path": str(path),
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": 1,
            "max_length": self.model.max_length,
            "load_ms": (perf_counter() - started) * 1000,
            "loading_method": "sentence_transformers.CrossEncoder / local-only / fp32",
            "trust_remote_code_required": spec.trust_remote_code,
            "trust_remote_code_enabled": spec.trust_remote_code,
            "input_format": "unmodified (query, passage) pair; no prompt/instruction",
            "score_semantics": (
                "raw single-label logit; identity activation; higher is better; "
                "model-specific, not calibrated"
            ),
            "parameter_count": sum(
                parameter.numel() for parameter in self.model.model.parameters()
            ),
            "snapshot_bytes": sum(
                file.stat().st_size for file in path.rglob("*") if file.is_file()
            ),
            "rss_before_load_bytes": before,
            "rss_after_load_bytes": after,
            "rss_load_delta_bytes": after - before
            if before is not None and after is not None
            else None,
            "runtime_versions": {
                name: version(name) for name in ("torch", "transformers", "sentence-transformers")
            },
        }

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        return normalize_scores(
            self.model.predict(
                pairs,
                batch_size=len(pairs),
                apply_softmax=False,
                prompt="",
                show_progress_bar=False,
            ),
            len(pairs),
        )


def rescore(row: dict, scores: list[float]) -> dict:
    case = CalibrationCase(
        **{key: row[key] for key in ("query_id", "language", "query", "expected_document")}
    )
    measured = describe_query(case, row["candidates"], normalize_scores(scores, 5))
    # The reused 13C shape includes legacy zero-threshold diagnostics; this bake-off
    # derives thresholds per model instead of exporting a shared zero operating point.
    measured.pop("expected_passes_zero")
    measured.pop("no_answer_false_accept_at_zero")
    measured["expected_e5_rank"] = row["expected_e5_rank"]
    return measured


def operating_metrics(queries: list[dict], threshold: float) -> dict:
    result = {}
    for language in ("overall", "en", "ru"):
        subset = (
            queries
            if language == "overall"
            else [row for row in queries if row["language"] == language]
        )
        pair = threshold_metrics(candidate_pairs(subset), threshold)
        query = threshold_metrics(query_decisions(subset), threshold)
        # Exclude only unretrievable positives from component recall. Keep every
        # candidate pair for precision and every no-answer query for abstention.
        retrievable = [
            row for row in subset if row["expected_document"] is None or row["expected_in_top5"]
        ]
        conditional = threshold_metrics(query_decisions(retrievable), threshold)
        positive_count = sum(row["expected_document"] is not None for row in subset)
        retrieval_misses = sum(
            row["expected_document"] is not None and not row["expected_in_top5"] for row in subset
        )
        relevance_misses = sum(
            row["expected_document"] is not None
            and row["expected_in_top5"]
            and row["expected_score"] < threshold
            for row in subset
        )
        result[language] = {
            "candidate_pairs": pair,
            "conditional_relevance_queries": conditional,
            "retrieval_aware_queries": query,
            "positive_query_count": positive_count,
            "retrievable_positive_query_count": positive_count - retrieval_misses,
            "maximum_possible_retrieval_recall": (
                (positive_count - retrieval_misses) / positive_count if positive_count else None
            ),
            "e5_retrieval_misses": retrieval_misses,
            "relevance_gate_false_negatives": relevance_misses,
            "relevance_model_policy_pass": pair["precision"] == 1
            and (conditional["recall"] or 0) >= 0.9
            and conditional["fpr"] == 0,
            "end_to_end_retrieval_policy_pass": pair["precision"] == 1
            and (query["recall"] or 0) >= 0.9
            and query["fpr"] == 0,
        }
    return result


def interval(valid: list[int], scores: list[float]) -> dict | None:
    if not valid:
        return None
    first, last = min(valid), max(valid)
    return {
        "lower": scores[first - 1] if first else None,
        "lower_inclusive": False,
        "upper": scores[last],
        "upper_inclusive": True,
        "notation": "(lower, upper]; null lower denotes -infinity",
    }


def threshold_search(queries: list[dict]) -> dict:
    observed = sorted({row["score"] for row in candidate_pairs(queries)})
    points = [operating_metrics(queries, value) for value in observed]
    valid = [
        index
        for index, point in enumerate(points)
        if all(point[language]["relevance_model_policy_pass"] for language in ("en", "ru"))
    ]
    per_language = {
        language: interval(
            [
                index
                for index, point in enumerate(points)
                if point[language]["relevance_model_policy_pass"]
            ],
            observed,
        )
        for language in ("en", "ru")
    }
    if valid:
        selected = max(valid)  # Highest valid threshold, no score-scale reuse across models.
        reason = "conservative upper boundary of the common valid interval"
    else:
        # Diagnostic only: never call this a policy-qualified threshold.
        safe = [
            index
            for index, point in enumerate(points)
            if point["overall"]["candidate_pairs"]["fp"] == 0
            and point["overall"]["retrieval_aware_queries"]["tp"] > 0
        ]
        selected = (
            max(
                safe,
                key=lambda index: (
                    min(
                        points[index][language]["conditional_relevance_queries"]["recall"] or 0
                        for language in ("en", "ru")
                    ),
                    points[index]["overall"]["conditional_relevance_queries"]["recall"],
                    observed[index],
                ),
            )
            if safe
            else None
        )
        reason = "best-effort zero-pair-FP diagnostic; NOT policy qualified"
    return {
        "qualification_policy": "relevance_model",
        "global_feasible": bool(valid),
        "end_to_end_global_feasible": any(
            all(point[language]["end_to_end_retrieval_policy_pass"] for language in ("en", "ru"))
            for point in points
        ),
        "global_interval": interval(valid, observed),
        "language_intervals": per_language,
        "selected_threshold": observed[selected] if selected is not None else None,
        "selection_reason": reason,
        "selected_metrics": points[selected] if selected is not None else None,
        "operating_points": points,
        "report_only": True,
    }


def policy_summary(queries: list[dict], search: dict) -> dict:
    """Report model eligibility and complete-pipeline quality at the selected threshold."""
    selected = search["selected_metrics"]
    ceiling = retrieval_ceiling(queries)
    summary = {
        "relevance_model_policy_pass": search["global_feasible"],
        "end_to_end_retrieval_policy_pass": (
            all(selected[language]["end_to_end_retrieval_policy_pass"] for language in ("en", "ru"))
            if selected
            else None
        ),
    }
    for language in ("en", "ru"):
        metrics = selected[language] if selected else None
        summary.update(
            {
                f"conditional_relevance_recall_{language}": (
                    metrics["conditional_relevance_queries"]["recall"] if metrics else None
                ),
                f"no_answer_fpr_{language}": (
                    metrics["retrieval_aware_queries"]["fpr"] if metrics else None
                ),
                f"end_to_end_retrieval_recall_{language}": (
                    metrics["retrieval_aware_queries"]["recall"] if metrics else None
                ),
                f"retrieval_miss_count_{language}": len(ceiling[language]["retrieval_misses"]),
                f"positive_query_count_{language}": ceiling[language]["positive_queries"],
                f"maximum_possible_retrieval_recall_{language}": (
                    ceiling[language]["maximum_retrieval_aware_recall"]
                ),
            }
        )
    return summary


def critical_cases(queries: list[dict], threshold: float | None) -> list[dict]:
    result = []
    for query_id, language in CRITICAL:
        row = next(
            item for item in queries if (item["query_id"], item["language"]) == (query_id, language)
        )
        target = row["expected_document"] if query_id != "N01" else "orion_05_embeddings.txt"
        candidate = next((item for item in row["candidates"] if item["filename"] == target), None)
        score = candidate["relevance_score"] if candidate else None
        result.append(
            {
                "query_id": query_id,
                "language": language,
                "query": row["query"],
                "document": target,
                "relevant": row["expected_document"] == target,
                "score": score,
                "threshold": threshold,
                "passes": score >= threshold
                if score is not None and threshold is not None
                else None,
                "not_in_frozen_candidates": candidate is None,
            }
        )
    return result


def latency_band(p95: float) -> str:
    if p95 <= 100:
        return "excellent"
    if p95 <= 200:
        return "acceptable"
    if p95 <= 350:
        return "possible but requires product tradeoff"
    return "probably too expensive for current live use"


def evaluate_model(spec: ModelSpec, dataset: dict, adapter) -> dict:
    inputs = [
        [(row["query"], dataset["texts"][item["filename"]]) for item in row["candidates"]]
        for row in dataset["queries"]
    ]
    started = perf_counter()
    first = adapter.score_pairs(inputs[0])
    first_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    adapter.score_pairs(inputs[0])
    warmup_ms = (perf_counter() - started) * 1000
    queries = []
    for row, pairs in zip(dataset["queries"], inputs, strict=True):
        started = perf_counter()
        scores = adapter.score_pairs(pairs)
        elapsed = (perf_counter() - started) * 1000
        queries.append({**rescore(row, scores), "batch_ms": elapsed})
    search = threshold_search(queries)
    quality = {
        language: pair_metrics(
            [row for row in candidate_pairs(queries) if row["language"] == language], []
        )
        for language in ("en", "ru")
    }
    latency = {
        "first_top5_ms": first_ms,
        "first_top5_scores": first,
        "warmup_ms": warmup_ms,
        "warm_top5_ms": distribution([row["batch_ms"] for row in queries]),
    }
    p95 = latency["warm_top5_ms"]["p95"]
    category = (
        "quality insufficient"
        if not search["global_feasible"]
        else "latency unsuitable"
        if p95 > 350
        else "strong production candidate"
        if p95 <= 200
        else "promising but needs real-KB validation"
    )
    return {
        "model_id": spec.model_id,
        "status": "ok",
        "configuration": adapter.metadata,
        "frozen_input_sha256": dataset["identity"]["input_sha256"],
        "queries": queries,
        "quality": quality,
        "threshold_search": search,
        "policy_summary": policy_summary(queries, search),
        "latency": latency,
        "latency_band": latency_band(p95),
        "recommendation": category,
        "critical_cases": critical_cases(queries, search["selected_threshold"]),
        "rss_after_inference_bytes": rss_bytes(),
    }


def failed_model(spec: ModelSpec, error: Exception, stage: str) -> dict:
    return {
        "model_id": spec.model_id,
        "status": "failed",
        "configuration": {
            "device": "cpu",
            "max_length": spec.max_length,
            "trust_remote_code_required": spec.trust_remote_code,
        },
        "recommendation": "incompatible with current runtime",
        "error": {"stage": stage, "type": type(error).__name__, "message": str(error)},
    }


def overall_outcome(reports: list[dict]) -> str:
    qualified = [
        report
        for report in reports
        if report["status"] == "ok"
        and report["policy_summary"]["relevance_model_policy_pass"]
        and report["latency"]["warm_top5_ms"]["p95"] <= 350
    ]
    if not qualified:
        return "no candidate meets requirements"
    chosen = min(
        qualified,
        key=lambda report: (
            report["latency"]["warm_top5_ms"]["p95"],
            report["configuration"].get("parameter_count", math.inf),
        ),
    )
    return f"recommend {chosen['model_id']} for production validation"


def run_models(dataset: dict, runner) -> dict:
    reports = []
    for spec in MODELS:
        try:
            report = runner(spec)
            if report["model_id"] != spec.model_id:
                raise ValueError("Worker returned a different model identity.")
            if (
                report["status"] == "ok"
                and report["frozen_input_sha256"] != dataset["identity"]["input_sha256"]
            ):
                raise ValueError("Worker dataset identity differs from parent.")
        except Exception as error:
            report = failed_model(spec, error, "worker")
        reports.append(report)
    return {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset["identity"],
        "models": reports,
        "outcome": overall_outcome(reports),
    }


def report_markdown(report: dict) -> str:
    lines = [
        "# Multilingual relevance model bake-off",
        "",
        "## Executive summary",
        "",
        report["outcome"],
        "",
        "Frozen candidates only. Raw scores are NOT numerically comparable across models.",
        "",
        "Model qualification uses conditional recall; complete-pipeline recall remains separate.",
        "",
        "| Model | EN model policy | RU model policy | Global interval | p95 ms | Recommendation |",
        "|---|---|---|---|---|---|",
    ]
    for model in report["models"]:
        if model["status"] == "failed":
            lines.append(
                f"| {model['model_id']} | unavailable | unavailable | unavailable | "
                f"unavailable | {model['recommendation']} |"
            )
        else:
            search = model["threshold_search"]
            lines.append(
                f"| {model['model_id']} | {search['language_intervals']['en']} | "
                f"{search['language_intervals']['ru']} | {search['global_interval']} | "
                f"{model['latency']['warm_top5_ms']['p95']:.2f} | {model['recommendation']} |"
            )
    lines.extend(
        [
            "",
            "## Relevance-model versus end-to-end retrieval qualification",
            "",
            "Model eligibility does not imply that the complete retrieval pipeline qualifies.",
        ]
    )
    for model in report["models"]:
        if model["status"] == "ok":
            lines.extend(
                [
                    "",
                    f"### {model['model_id']}",
                    "",
                    "```json",
                    json.dumps(model["policy_summary"], indent=2),
                    "```",
                ]
            )
    lines.extend(
        [
            "",
            "## Frozen 13C dataset identity / retrieval ceiling",
            "",
            "```json",
            json.dumps(report["dataset"], indent=2),
            "```",
            "Retrieval misses are not relevance-model failures. "
            "Frozen RU P06 cannot be recovered by changing a scorer.",
            "Threshold intervals are (lower, upper] because keep uses score >= T. "
            "Null lower means -infinity.",
            "Best-effort diagnostic thresholds do NOT relax or satisfy the declared policy.",
        ]
    )
    for language, ceiling in report["dataset"]["retrieval_ceiling"].items():
        positives = ceiling["positive_queries"]
        misses = len(ceiling["retrieval_misses"])
        maximum = ceiling["maximum_retrieval_aware_recall"]
        if maximum is not None:
            lines.append(
                f"{language.upper()}: {positives} positive queries, {misses} retrieval misses; "
                f"maximum Top-5 end-to-end recall = {positives - misses}/{positives} "
                f"= {maximum:.4f}."
            )
            if maximum < 0.9:
                lines.append(
                    f"The complete {language.upper()} E5 Top-5 pipeline cannot meet the 0.90 "
                    "end-to-end recall target regardless of the relevance model."
                )
    lines.extend(
        [
            "",
            "## Critical hard-case comparison",
            "",
            "| Model | Case | Language | Document | Raw score | Relevant | Threshold | Pass |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for model in report["models"]:
        for case in model.get("critical_cases", []):
            lines.append(
                f"| {model['model_id']} | {case['query_id']} | {case['language']} | "
                f"{case['document']} | {case['score']} | {case['relevant']} | "
                f"{case['threshold']} | {case['passes']} |"
            )
    for model in report["models"]:
        lines.extend(["", f"## {model['model_id']}", ""])
        if model["status"] == "failed":
            lines.extend(["```json", json.dumps(model, indent=2), "```"])
            continue
        for title, key in [
            ("Model configuration / size", "configuration"),
            ("EN/RU quality", "quality"),
            ("Threshold feasibility / retrieval-aware tradeoffs", "threshold_search"),
            ("CPU latency", "latency"),
        ]:
            lines.extend([f"### {title}", "", "```json", json.dumps(model[key], indent=2), "```"])
        lines.extend(
            [
                "### Critical hard cases (behavior, not cross-model score magnitude)",
                "",
                "| Case | Lang | Document | Raw score | Relevant | Threshold | Pass |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for case in model["critical_cases"]:
            lines.append(
                f"| {case['query_id']} | {case['language']} | {case['document']} | "
                f"{case['score']} | {case['relevant']} | {case['threshold']} | {case['passes']} |"
            )
        lines.append(
            f"Approximate RSS after inference: {model['rss_after_inference_bytes']} bytes."
        )
    lines.extend(
        [
            "",
            "## Recommendation limitations",
            "",
            "Same-set thresholds, small synthetic corpus; no production setting is changed.",
            "Selection requires BOTH languages' relevance-model policy, then CPU latency/size. "
            "No public leaderboard ranking.",
            "CPU p95 <=100ms excellent; <=200ms acceptable; "
            "<=350ms product tradeoff; >350ms expensive.",
            "Each model uses a fresh process with the same thread count; "
            "RSS includes Python/torch and allocator memory.",
        ]
    )
    return "\n".join(lines) + "\n"


def save_report(report: dict, directory: Path) -> None:
    names = [f"relevance_model_bakeoff.{suffix}" for suffix in ("json", "csv")]
    names.append("relevance_model_bakeoff_report.md")
    if any((directory / name).exists() for name in names):
        raise FileExistsError("Bake-off outputs exist; choose a new directory.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / names[0]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = [
        "model_id",
        "status",
        "error",
        "query_id",
        "language",
        "query",
        "expected_document",
        "candidate_rank",
        "filename",
        "similarity",
        "relevance_score",
        "relevant",
        "kind",
        "selected_threshold",
        "passes",
        "batch_ms",
        "relevance_model_policy_pass",
        "end_to_end_retrieval_policy_pass",
    ]
    fields.extend(
        f"{name}_{language}"
        for language in ("en", "ru")
        for name in (
            "conditional_relevance_recall",
            "no_answer_fpr",
            "end_to_end_retrieval_recall",
            "retrieval_miss_count",
            "positive_query_count",
            "maximum_possible_retrieval_recall",
        )
    )
    with (directory / names[1]).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for model in report["models"]:
            if model["status"] == "failed":
                writer.writerow(
                    {
                        "model_id": model["model_id"],
                        "status": "failed",
                        "error": str(model["error"]),
                    }
                )
                continue
            threshold = model["threshold_search"]["selected_threshold"]
            for row in model["queries"]:
                for item in row["candidates"]:
                    writer.writerow(
                        {
                            "model_id": model["model_id"],
                            "status": "ok",
                            **{
                                key: row[key]
                                for key in ("query_id", "language", "query", "expected_document")
                            },
                            **item,
                            **model["policy_summary"],
                            "selected_threshold": threshold,
                            "passes": item["relevance_score"] >= threshold
                            if threshold is not None
                            else None,
                            "batch_ms": row["batch_ms"],
                        }
                    )
    (directory / names[2]).write_text(report_markdown(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-results",
        type=Path,
        default=Path("data/relevance_calibration/results/live_relevance_results.json"),
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/relevance_calibration/manifest.jsonl")
    )
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("data/retrieval_benchmark/manifest.jsonl")
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=Path("../docs/orion_retrieval_kb_12_files")
    )
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".meeting-copilot/models")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/relevance_model_bakeoff/results")
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--allow-gte-remote-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--worker", choices=[spec.model_id for spec in MODELS], help=argparse.SUPPRESS
    )
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.timeout_seconds < 1:
        parser.error("Threads and worker timeout must be positive.")
    dataset = load_frozen(args.frozen_results, args.corpus_dir, args.manifest, args.source_manifest)
    if args.dry_run:
        print(
            f"Validated {dataset['identity']['query_count']} frozen queries / "
            f"{dataset['identity']['pair_count']} pairs; no E5 retrieval or models loaded."
        )
        print(json.dumps(dataset["identity"]["retrieval_ceiling"], indent=2))
        print("These are end-to-end retrieval ceilings, not relevance-model eligibility limits.")
        return
    if args.worker:
        if args.worker_output is None:
            parser.error("Internal worker requires --worker-output.")
        spec = next(spec for spec in MODELS if spec.model_id == args.worker)
        stage = "load"
        try:
            adapter = ModelAdapter(
                spec, args.cache_dir / spec.cache_name, args.threads, args.allow_gte_remote_code
            )
            stage = "scoring"
            report = evaluate_model(spec, dataset, adapter)
        except Exception as error:
            report = failed_model(spec, error, stage)
            report["configuration"]["resolved_local_path"] = str(
                (args.cache_dir / spec.cache_name).expanduser().resolve()
            )
            report["error"]["traceback"] = traceback.format_exc()
        args.worker_output.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Bake-off output directory is not empty.")

    def runner(spec):
        with tempfile.TemporaryDirectory(prefix="meeting-copilot-bakeoff-") as temporary:
            output = Path(temporary) / "worker.json"
            command = [
                sys.executable,
                "-m",
                "meeting_copilot_backend.relevance_bakeoff",
                "--worker",
                spec.model_id,
                "--worker-output",
                str(output),
                "--threads",
                str(args.threads),
            ]
            for flag, value in [
                ("--frozen-results", args.frozen_results),
                ("--manifest", args.manifest),
                ("--source-manifest", args.source_manifest),
                ("--corpus-dir", args.corpus_dir),
                ("--cache-dir", args.cache_dir),
            ]:
                command.extend([flag, str(value.resolve())])
            if args.allow_gte_remote_code:
                command.append("--allow-gte-remote-code")
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": str(args.threads),
                "MKL_NUM_THREADS": str(args.threads),
                "TOKENIZERS_PARALLELISM": "false",
            }
            print(f"CPU worker: {spec.model_id}", flush=True)
            result = subprocess.run(
                command,
                env=environment,
                capture_output=True,
                text=True,
                timeout=args.timeout_seconds,
                check=False,
            )
            if result.returncode != 0 or not output.exists():
                raise RuntimeError(
                    f"Worker failed exit={result.returncode}: {result.stderr[-4000:]}"
                )
            report = json.loads(output.read_text(encoding="utf-8"))
            if result.stderr:
                report["worker_stderr_tail"] = result.stderr[-4000:]
            return report

    report = run_models(dataset, runner)
    save_report(report, args.output_dir)
    print(report_markdown(report))


if __name__ == "__main__":
    main()
