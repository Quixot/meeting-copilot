"""Measurement-only CPU cross-encoder relevance/abstention experiment, without a database."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from meeting_copilot_backend.retrieval_benchmark import load_manifest
from meeting_copilot_backend.retrieval_comparison import (
    POLICIES,
    BenchmarkEncoder,
    load_corpus,
    normalized_vectors,
)

MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
SCORE_SEMANTICS = (
    "raw single-label relevance logit; identity activation; higher is better; not a probability"
)


class PairSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query_id: str
    language: Literal["en", "ru"]
    query: str
    relevant: bool
    kind: Literal["positive", "hard_negative", "no_answer"]
    document: str | None = None
    candidate_rank: int | None = None

    @model_validator(mode="after")
    def validate_pair(self) -> PairSpec:
        if not self.query.strip() or not self.query_id.strip():
            raise ValueError("Query and ID must be nonempty.")
        if (self.document is None) == (self.candidate_rank is None):
            raise ValueError("Specify exactly one document or candidate_rank.")
        if self.candidate_rank is not None and self.candidate_rank not in (1, 2, 3):
            raise ValueError("No-answer candidate ranks must be 1..3.")
        if self.relevant != (self.kind == "positive"):
            raise ValueError("Only positive pairs may be labeled relevant.")
        if self.kind != "no_answer" and self.document is None:
            raise ValueError("Positive/hard-negative documents must be concrete.")
        return self


def load_pairs(path: Path) -> list[PairSpec]:
    pairs = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            pair = PairSpec.model_validate_json(line)
            key = (pair.query_id, pair.language, pair.document, pair.candidate_rank)
            if key in seen:
                raise ValueError("Duplicate pair.")
            seen.add(key)
            pairs.append(pair)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    if not pairs:
        raise ValueError("Empty relevance manifest.")
    groups = {}
    for pair in pairs:
        key = (pair.query_id, pair.language)
        identity = (pair.query, pair.kind == "no_answer")
        if key in groups and groups[key] != identity:
            raise ValueError("A query ID/language must have one text and answerability label.")
        groups[key] = identity
    return pairs


def distribution(values: list[float]) -> dict[str, object]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": median(values) if values else None,
        "mean": mean(values) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
        "max": max(values) if values else None,
        "values": values,
    }


def threshold_metrics(rows: list[dict], threshold: float) -> dict[str, object]:
    tp = sum(row["relevant"] and row["score"] >= threshold for row in rows)
    fp = sum(not row["relevant"] and row["score"] >= threshold for row in rows)
    fn = sum(row["relevant"] and row["score"] < threshold for row in rows)
    tn = sum(not row["relevant"] and row["score"] < threshold for row in rows)
    return {
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "fnr": fn / (tp + fn) if tp + fn else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def pair_metrics(rows: list[dict], thresholds: list[float]) -> dict[str, object]:
    positive = [row["score"] for row in rows if row["relevant"]]
    negative = [row["score"] for row in rows if not row["relevant"]]
    auc = (
        (
            sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
            / (len(positive) * len(negative))
        )
        if positive and negative
        else None
    )
    # Tie-grouped average precision (step-integral PR AUC), not trapezoidal interpolation.
    ap = 0.0
    previous_recall = 0.0
    for threshold in sorted({row["score"] for row in rows}, reverse=True):
        point = threshold_metrics(rows, threshold)
        recall = point["recall"] or 0
        ap += (recall - previous_recall) * (point["precision"] or 0)
        previous_recall = recall
    return {
        "positive": distribution(positive),
        "negative": distribution(negative),
        "hard_negative": distribution(
            [row["score"] for row in rows if row["kind"] == "hard_negative"]
        ),
        "no_answer": distribution([row["score"] for row in rows if row["kind"] == "no_answer"]),
        "roc_auc": auc,
        "pr_auc_average_precision": ap if positive else None,
        "thresholds_report_only": [threshold_metrics(rows, threshold) for threshold in thresholds],
    }


def rerank(ranking: list[dict], scores: list[float], expected: str | None, top_k: int = 3) -> dict:
    candidates = ranking[:top_k]
    if len(candidates) != len(scores):
        raise ValueError("Cross-encoder scores must match candidate count.")
    scored = [
        {**item, "relevance_score": score} for item, score in zip(candidates, scores, strict=True)
    ]
    after = sorted(scored, key=lambda item: (-item["relevance_score"], item["filename"]))

    def rank(items):
        return next(
            (index for index, item in enumerate(items, 1) if item["filename"] == expected), None
        )

    return {
        "before": scored,
        "after": after,
        "expected": expected,
        "before_rank": rank(scored),
        "after_rank": rank(after),
        "missing_from_candidates": expected is not None and rank(scored) is None,
        "max_score": max(scores),
        "mean_score": mean(scores),
        "score_gap": after[0]["relevance_score"] - after[1]["relevance_score"],
    }


def ranking_metrics(rows: list[dict]) -> dict:
    result = {}
    for language in ("en", "ru"):
        subset = [row for row in rows if row["language"] == language and row["expected"]]
        result[language] = {}
        for side in ("before", "after"):
            ranks = [row[f"{side}_rank"] for row in subset]
            result[language][side] = {
                "count": len(ranks),
                "top_1_accuracy": mean(rank == 1 for rank in ranks) if ranks else None,
                "top_3_recall": mean(rank is not None and rank <= 3 for rank in ranks)
                if ranks
                else None,
                "mrr_at_3": mean(1 / rank if rank else 0 for rank in ranks) if ranks else None,
            }
    return result


class Scorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CPUScorer:
    def __init__(self, path: Path | None, allow_download: bool) -> None:
        if path is not None and not path.expanduser().is_dir():
            raise FileNotFoundError(f"Missing local cross-encoder: {path}")
        source = str(path.expanduser().resolve()) if path else MODEL_ID
        print(f"Loading cross-encoder model={MODEL_ID} source={source} device=cpu", flush=True)
        started = perf_counter()
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            source,
            device="cpu",
            local_files_only=path is not None or not allow_download,
            activation_fn=torch.nn.Identity(),
        )
        if self.model.config.num_labels != 1:
            raise RuntimeError(
                "Expected a single-label relevance model; no alternative will be selected."
            )
        self.metadata = {
            "model": MODEL_ID,
            "source": source,
            "device": "cpu",
            "load_ms": (perf_counter() - started) * 1000,
            "parameter_count": sum(
                parameter.numel() for parameter in self.model.model.parameters()
            ),
            "local_snapshot_bytes": sum(
                p.stat().st_size for p in path.expanduser().rglob("*") if p.is_file()
            )
            if path
            else None,
            "torch_threads": torch.get_num_threads(),
            "max_length": self.model.max_length,
            "score_semantics": SCORE_SEMANTICS,
        }

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        values = np.asarray(
            self.model.predict(
                pairs,
                batch_size=len(pairs),
                apply_softmax=False,
                prompt="",
                show_progress_bar=False,
            )
        ).reshape(-1)
        if len(values) != len(pairs) or not np.isfinite(values).all():
            raise ValueError("Cross-encoder returned invalid or nonfinite scores.")
        return [float(value) for value in values]


def load_inputs(manifest: Path, e5_path: Path, corpus: Path, query_manifest: Path):
    specs = load_pairs(manifest)
    source_pairs = load_manifest(query_manifest)
    documents = load_corpus(corpus, source_pairs)
    saved = json.loads(e5_path.read_text(encoding="utf-8"))
    config = saved["configuration"]
    if (
        config["model"] != POLICIES[1].model_id
        or config["query_prefix"] != "query: "
        or config["document_prefix"] != "passage: "
        or not config["normalize_embeddings"]
    ):
        raise ValueError("Expected saved E5 rankings with the correct query/passage policy.")
    if config["manifest_sha256"] != hashlib.sha256(query_manifest.read_bytes()).hexdigest():
        raise ValueError("Original query manifest differs from saved E5 run.")
    if saved["documents"] != [
        {"filename": doc.filename, "sha256": doc.sha256} for doc in documents
    ]:
        raise ValueError("Corpus hashes/order differ from saved E5 run.")
    saved_queries = {
        (row["query_id"], row["language"]): row
        for row in saved["queries"]
        if row["expected_document"]
    }
    known = {doc.filename for doc in documents}
    for source in source_pairs:
        if source.expected_document is None:
            continue
        for language in ("en", "ru"):
            row = saved_queries[(source.query_id, language)]
            if (
                row["query"] != getattr(source, language)
                or row["expected_document"] != source.expected_document
            ):
                raise ValueError("Saved E5 query/expectation differs from original manifest.")
            if (
                set(item["filename"] for item in row["full_ranking"]) != known
                or len(row["full_ranking"]) != 12
            ):
                raise ValueError("Saved full ranking must contain all 12 documents exactly once.")
    for spec in specs:
        if spec.document is not None and spec.document not in known:
            raise ValueError(f"Unknown ORION document in pair manifest: {spec.document}")
        if spec.kind == "no_answer":
            continue
        row = saved_queries[(spec.query_id, spec.language)]
        if spec.query != row["query"] or spec.document not in known:
            raise ValueError("Pair query/document differs from saved corpus.")
        if spec.relevant != (spec.document == row["expected_document"]):
            raise ValueError("Relevance label conflicts with expected document.")
        if spec.kind == "hard_negative":
            choices = row["full_ranking"]
            target = (
                choices[1] if choices[1]["filename"] != row["expected_document"] else choices[2]
            )
            if spec.document != target["filename"]:
                raise ValueError(
                    "Hard negative must be saved E5 rank-2 (rank-3 if rank-2 is relevant)."
                )
    for key in saved_queries:
        selected = [spec for spec in specs if (spec.query_id, spec.language) == key]
        if not any(spec.relevant for spec in selected) or not any(
            spec.kind == "hard_negative" for spec in selected
        ):
            raise ValueError(f"Missing positive or hard negative for {key}.")
    for language in ("en", "ru"):
        groups = {}
        for spec in specs:
            if spec.kind == "no_answer" and spec.language == language:
                groups.setdefault(spec.query_id, []).append(spec)
        if len(groups) != 6 or any(len(group) != 3 for group in groups.values()):
            raise ValueError("Require six no-answer queries with three candidates per language.")
    return specs, documents, saved_queries


def no_answer_rankings(specs, documents, encoder):
    vectors = normalized_vectors(
        encoder.encode(["passage: " + doc.text for doc in documents]), len(documents)
    )
    result = {}
    for spec in specs:
        key = (spec.query_id, spec.language)
        if spec.kind != "no_answer" or key in result:
            continue
        query = normalized_vectors(encoder.encode(["query: " + spec.query]), 1)
        if query.shape[1] != vectors.shape[1]:
            raise ValueError("E5 query/document dimension mismatch.")
        result[key] = sorted(
            [
                {"filename": doc.filename, "similarity": float(score)}
                for doc, score in zip(documents, vectors @ query[0], strict=True)
            ],
            key=lambda item: (-item["similarity"], item["filename"]),
        )
    return result


def evaluate(
    specs,
    documents,
    saved_queries,
    negative_rankings,
    scorer: Scorer,
    thresholds: list[float],
    latency_budget_ms: float,
) -> dict:
    texts = {doc.filename: doc.text for doc in documents}
    rankings = {key: row["full_ranking"] for key, row in saved_queries.items()}
    rankings.update(negative_rankings)
    pair_rows = []
    for spec in specs:
        document = (
            spec.document
            or rankings[(spec.query_id, spec.language)][spec.candidate_rank - 1]["filename"]
        )
        started = perf_counter()
        scores = scorer.score([(spec.query, texts[document])])
        pair_rows.append(
            {
                **spec.model_dump(),
                "document": document,
                "score": scores[0],
                "latency_ms": (perf_counter() - started) * 1000,
            }
        )
    batches = []
    diagnostic = None
    seen = set()
    for spec in specs:
        key = (spec.query_id, spec.language)
        if key in seen:
            continue
        seen.add(key)
        candidates = rankings[key][:3]
        started = perf_counter()
        scores = scorer.score([(spec.query, texts[item["filename"]]) for item in candidates])
        elapsed = (perf_counter() - started) * 1000
        expected = saved_queries[key]["expected_document"] if key in saved_queries else None
        batches.append(
            {
                "query_id": spec.query_id,
                "language": spec.language,
                "query": spec.query,
                "latency_ms": elapsed,
                **rerank(candidates, scores, expected),
            }
        )
        if key == ("Q08", "ru"):
            five = rankings[key][:5]
            diagnostic = rerank(
                five,
                scorer.score([(spec.query, texts[item["filename"]]) for item in five]),
                expected,
                5,
            )
    metrics = {
        language: pair_metrics(
            [row for row in pair_rows if row["language"] == language], thresholds
        )
        for language in ("en", "ru")
    }
    metrics["overall"] = pair_metrics(pair_rows, thresholds)
    latency = {
        "single_pair_ms": distribution([row["latency_ms"] for row in pair_rows]),
        "batch_of_3_ms": distribution([row["latency_ms"] for row in batches]),
    }
    ranking = ranking_metrics(batches)
    # Deliberately conservative, disclosed in the report; never applied to production.
    gate = any(
        all(
            point["precision"] == 1 and point["recall"] is not None and point["recall"] >= 0.9
            for point in [
                threshold_metrics(
                    [row for row in pair_rows if row["language"] == language], threshold
                )
                for language in ("en", "ru")
            ]
        )
        for threshold in thresholds
    )
    improved = any(
        ranking[language]["after"]["mrr_at_3"] > ranking[language]["before"]["mrr_at_3"]
        for language in ("en", "ru")
    )
    regressed = any(
        ranking[language]["after"]["mrr_at_3"] < ranking[language]["before"]["mrr_at_3"]
        for language in ("en", "ru")
    )
    if latency["batch_of_3_ms"]["p95"] > latency_budget_ms:
        recommendation = "latency too high for live use"
    elif gate and improved and not regressed:
        recommendation = "strong candidate for production relevance gate"
    elif gate:
        recommendation = "useful for abstention but unnecessary for reranking"
    elif improved and not regressed:
        recommendation = "useful as reranker but not reliable for abstention"
    else:
        recommendation = "insufficient separation"
    return {
        "pairs": pair_rows,
        "pair_metrics": metrics,
        "ranking_metrics": ranking,
        "reranking": batches,
        "q08_ru_top5_diagnostic": diagnostic,
        "no_answer": [row for row in batches if row["expected"] is None],
        "answer_present_top3": [
            row for row in batches if row["expected"] and not row["missing_from_candidates"]
        ],
        "abstention_summary": {
            "no_answer_max_scores": distribution(
                [row["max_score"] for row in batches if row["expected"] is None]
            ),
            "no_answer_e5_top1_scores": distribution(
                [row["before"][0]["relevance_score"] for row in batches if row["expected"] is None]
            ),
            "answer_present_max_scores": distribution(
                [
                    row["max_score"]
                    for row in batches
                    if row["expected"] and not row["missing_from_candidates"]
                ]
            ),
        },
        "latency": latency,
        "recommendation": recommendation,
        "latency_budget_ms": latency_budget_ms,
        "thresholds_report_only": True,
    }


def markdown(report: dict) -> str:
    lines = [
        "# Cross-encoder relevance / abstention experiment",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(report["configuration"], indent=2),
        "```",
        "",
        "## Dataset composition",
        "",
        str(dict(Counter(row["kind"] for row in report["pairs"]))),
        "",
        "## EN/RU distributions, AUC and threshold tradeoffs",
        "",
        "Scores are raw logits, not calibrated probabilities. Thresholds are report-only.",
    ]
    for language, metrics in report["pair_metrics"].items():
        lines.extend(["", f"### {language}", "", "```json", json.dumps(metrics, indent=2), "```"])
    for title, key in [
        ("Before/after reranking metrics", "ranking_metrics"),
        ("E5 before and cross-encoder after; missing candidates", "reranking"),
        ("Q08 RU Top-5 diagnostic (not production top-k)", "q08_ru_top5_diagnostic"),
        ("No-answer abstention", "no_answer"),
        ("No-answer vs answer-present score distributions", "abstention_summary"),
        ("Positive queries with answer present in Top-3", "answer_present_top3"),
        ("CPU latency", "latency"),
    ]:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "```json",
                json.dumps(report[key], ensure_ascii=False, indent=2),
                "```",
            ]
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            report["recommendation"],
            "",
            "Exploratory same-set thresholds: no held-out validation or score calibration.",
            "Gate guidance requires one threshold with precision=1 and recall>=0.9 in BOTH",
            "languages. Reranking improvement means MRR@3 improves without language regression.",
            f"A batch-of-3 p95 over {report['latency_budget_ms']}ms exceeds the configured",
            "experimental latency budget. All guidance is corpus-local, not production policy.",
            "MRR@3 gives zero credit when expected documents are missing from candidates.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(report: dict, directory: Path) -> None:
    names = (
        "cross_encoder_results.json",
        "cross_encoder_results.csv",
        "cross_encoder_report.md",
        "resolved_manifest.jsonl",
    )
    if any((directory / name).exists() for name in names):
        raise FileExistsError("Benchmark outputs already exist; choose a new directory.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cross_encoder_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    rows = report["pairs"]
    with (directory / "cross_encoder_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "resolved_manifest.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k not in {"score", "latency_ms", "candidate_rank"}
                },
                ensure_ascii=False,
            )
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    (directory / "cross_encoder_report.md").write_text(markdown(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/relevance_benchmark/manifest.jsonl")
    )
    parser.add_argument(
        "--e5-results",
        type=Path,
        default=Path("data/retrieval_benchmark/results/multilingual-e5-small_comparison.json"),
    )
    parser.add_argument(
        "--query-manifest", type=Path, default=Path("data/retrieval_benchmark/manifest.jsonl")
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=Path("../docs/orion_retrieval_kb_12_files")
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--e5-model-path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/relevance_benchmark/results"))
    parser.add_argument("--thresholds", nargs="+", type=float, default=[-10, -5, -2, 0, 2, 5, 10])
    parser.add_argument("--latency-budget-ms", type=float, default=250)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        not all(math.isfinite(value) for value in args.thresholds)
        or not math.isfinite(args.latency_budget_ms)
        or args.latency_budget_ms <= 0
    ):
        parser.error("Thresholds must be finite and latency budget positive.")
    specs, documents, saved = load_inputs(
        args.manifest, args.e5_results, args.corpus_dir, args.query_manifest
    )
    if args.dry_run:
        print(
            f"Validated {len(specs)} pair specifications; "
            "24 positive and saved E5 hard negatives; no models loaded."
        )
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Output directory is nonempty; choose a new directory.")
    e5 = BenchmarkEncoder(POLICIES[1], args.e5_model_path, args.allow_download)
    negatives = no_answer_rankings(specs, documents, e5)
    e5_configuration = {
        "model": POLICIES[1].model_id,
        "source": str(args.e5_model_path) if args.e5_model_path else "model-id/cache",
        "dimensions": e5.reported_dimension,
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
        "normalize_embeddings": True,
        "device": "cpu",
    }
    del e5
    scorer = CPUScorer(args.model_path, args.allow_download)
    warmup_started = perf_counter()
    scorer.score([("warmup", "warmup")])
    warmup_ms = (perf_counter() - warmup_started) * 1000
    report = evaluate(
        specs, documents, saved, negatives, scorer, args.thresholds, args.latency_budget_ms
    )
    report["configuration"] = {
        **scorer.metadata,
        "no_answer_e5_configuration": e5_configuration,
        "warmup_ms": warmup_ms,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "e5_results_sha256": hashlib.sha256(args.e5_results.read_bytes()).hexdigest(),
        "corpus": [{"filename": doc.filename, "sha256": doc.sha256} for doc in documents],
        "runtime_versions": {
            name: version(name) for name in ("sentence-transformers", "torch", "transformers")
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    write_outputs(report, args.output_dir)
    print(markdown(report))


if __name__ == "__main__":
    main()
