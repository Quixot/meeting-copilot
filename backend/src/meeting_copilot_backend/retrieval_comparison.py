"""In-memory BGE/E5 experiment: no database access or production vector changes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Protocol

import numpy as np

from meeting_copilot_backend.chunking import ExtractedUnit, chunk_units
from meeting_copilot_backend.embeddings import QUERY_PREFIX
from meeting_copilot_backend.retrieval_benchmark import (
    MODEL,
    SCORE_SEMANTICS,
    QueryPair,
    aggregate,
    load_manifest,
)


@dataclass(frozen=True)
class EncodingPolicy:
    model_id: str
    query_prefix: str
    document_prefix: str


POLICIES = (
    EncodingPolicy(MODEL, QUERY_PREFIX, ""),
    EncodingPolicy("intfloat/multilingual-e5-small", "query: ", "passage: "),
)


@dataclass(frozen=True)
class CorpusDocument:
    filename: str
    text: str
    sha256: str


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class BenchmarkEncoder:
    """Model loading is explicit and runtime-only; never used in ordinary tests."""

    def __init__(
        self, policy: EncodingPolicy, local_path: Path | None, allow_download: bool
    ) -> None:
        if local_path is not None:
            local_path = local_path.expanduser().resolve()
            if not local_path.is_dir():
                raise FileNotFoundError(f"Local model directory not found: {local_path}")
        source = str(local_path) if local_path else policy.model_id
        print(f"Loading benchmark model={policy.model_id} source={source} device=cpu")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            source, device="cpu", local_files_only=local_path is not None or not allow_download
        )
        self.reported_dimension = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        # Prefixes are applied explicitly by run_model, not implicitly by encode_query.
        return self.model.encode(
            texts, normalize_embeddings=True, batch_size=32, prompt=""
        ).tolist()


def load_corpus(directory: Path, pairs: list[QueryPair]) -> list[CorpusDocument]:
    names = sorted({pair.expected_document for pair in pairs if pair.expected_document})
    if len(names) != 12:
        raise ValueError("The comparison requires exactly 12 expected ORION documents.")
    documents = []
    for name in names:
        if Path(name).name != name:
            raise ValueError("Expected documents must be filenames, not paths.")
        path = directory / name
        raw = path.read_bytes()
        # TXT extraction is UTF-8 in production; reuse the unchanged production chunker.
        chunks = chunk_units([ExtractedUnit(raw.decode("utf-8"))])
        if len(chunks) != 1:
            raise ValueError(f"{name}: expected one semantic unit, found {len(chunks)} chunks.")
        documents.append(CorpusDocument(name, chunks[0].text, hashlib.sha256(raw).hexdigest()))
    return documents


def normalized_vectors(vectors: list[list[float]], count: int) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != count or values.shape[1] == 0:
        raise ValueError("Embedding count or dimension is invalid.")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms == 0):
        raise ValueError("Embeddings must be finite and nonzero.")
    return values / norms


def measure_full_rank(
    pair: QueryPair, language: str, ranked: list[dict[str, object]]
) -> dict[str, object]:
    rank = next(
        (
            index
            for index, item in enumerate(ranked, 1)
            if item["filename"] == pair.expected_document
        ),
        None,
    )
    if pair.expected_document is not None and rank is None:
        raise ValueError("Expected document absent from full ranking.")
    return {
        "query_id": pair.query_id,
        "language": language,
        "query": getattr(pair, language),
        "expected_document": pair.expected_document,
        "expected_rank": rank,
        "reciprocal_rank": 1 / rank if rank else None,
        "score_of_expected_document": ranked[rank - 1]["similarity"] if rank else None,
        "expected_at_rank_1": rank == 1 if rank else None,
        "expected_in_top_3": rank <= 3 if rank else None,
        "rank_1_document": ranked[0]["filename"],
        "rank_1_similarity": ranked[0]["similarity"],
        "results": ranked[:3],
        "full_ranking": ranked,
    }


def aggregate_full(rows: list[dict[str, object]]) -> dict[str, object]:
    # Reuse 12F accuracy, recall, pair consistency, and score-distribution calculations.
    metrics = aggregate(rows)
    for language, values in metrics["languages"].items():
        positives = [
            row for row in rows if row["language"] == language and row["expected_document"]
        ]
        ranks = [row["expected_rank"] for row in positives]
        values.pop("mean_rank_found_in_top_3")
        values.update(
            mean_expected_rank=mean(ranks),
            median_expected_rank=median(ranks),
            mrr=mean(row["reciprocal_rank"] for row in positives),
        )
    grouped: dict[str, dict[str, int]] = {}
    for row in rows:
        if row["expected_document"]:
            grouped.setdefault(row["query_id"], {})[row["language"]] = row["expected_rank"]
    metrics["pair_consistency"]["mean_absolute_rank_difference"] = mean(
        abs(pair["en"] - pair["ru"]) for pair in grouped.values()
    )
    # Full rankings observe relevant similarities even for Top-3 misses.
    analysis = metrics["threshold_analysis"]
    analysis["complete_observations"] = True
    if analysis["observed_scores_separated"]:
        analysis["experimental_candidate_threshold"] = (
            analysis["lowest_positive_relevant_similarity"]
            + analysis["highest_negative_top_1_similarity"]
        ) / 2
    return metrics


def run_model(
    policy: EncodingPolicy,
    encoder: Encoder,
    documents: list[CorpusDocument],
    pairs: list[QueryPair],
    manifest_sha256: str,
) -> dict[str, object]:
    started = perf_counter()
    passages = [policy.document_prefix + document.text for document in documents]
    vectors = normalized_vectors(encoder.encode(passages), len(documents))
    passage_ms = (perf_counter() - started) * 1000
    dimension = vectors.shape[1]
    if getattr(encoder, "reported_dimension", dimension) != dimension:
        raise ValueError("Reported model dimension differs from encoded vectors.")
    rows = []
    for pair in pairs:
        for language in ("en", "ru"):
            started = perf_counter()
            query = policy.query_prefix + getattr(pair, language)
            query_vector = normalized_vectors(encoder.encode([query]), 1)
            if query_vector.shape[1] != dimension:
                raise ValueError("Query/document embedding dimensions differ.")
            scores = np.clip(vectors @ query_vector[0], -1.0, 1.0)
            ranked = sorted(
                [
                    {"filename": doc.filename, "similarity": float(score)}
                    for doc, score in zip(documents, scores, strict=True)
                ],
                key=lambda item: (-item["similarity"], item["filename"]),
            )
            row = measure_full_rank(pair, language, ranked)
            row["latency_ms"] = round((perf_counter() - started) * 1000, 3)
            rows.append(row)
    return {
        "schema_version": 1,
        "experiment": "in_memory_full_rank",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "model": policy.model_id,
            "dimensions": dimension,
            "device": "cpu",
            "query_prefix": policy.query_prefix,
            "document_prefix": policy.document_prefix,
            "normalize_embeddings": True,
            "score_semantics": SCORE_SEMANTICS,
            "manifest_sha256": manifest_sha256,
            "ranking_tie_break": "filename ascending",
            "passage_encoding_ms": round(passage_ms, 3),
        },
        "documents": [{"filename": doc.filename, "sha256": doc.sha256} for doc in documents],
        "queries": rows,
        "metrics": aggregate_full(rows),
    }


def compare_models(baseline: dict[str, object], candidate: dict[str, object]) -> dict[str, object]:
    if baseline["documents"] != candidate["documents"]:
        raise ValueError("Corpus hashes/order differ; results are not comparable.")
    if (
        baseline["configuration"]["manifest_sha256"]
        != candidate["configuration"]["manifest_sha256"]
    ):
        raise ValueError("Manifest hashes differ.")
    fields = ("query_id", "language", "query", "expected_document")

    def identity(report: dict[str, object]) -> list[tuple[object, ...]]:
        return [tuple(row[field] for field in fields) for row in report["queries"]]

    if identity(baseline) != identity(candidate):
        raise ValueError("Queries/order/expectations differ.")
    deltas = {
        language: {
            metric: candidate["metrics"]["languages"][language][metric]
            - baseline["metrics"]["languages"][language][metric]
            for metric in ("top_1_accuracy", "top_3_recall", "mrr", "mean_expected_rank")
        }
        for language in ("en", "ru")
    }
    ru = deltas["ru"]
    en = deltas["en"]
    strong = (
        candidate["metrics"]["languages"]["ru"]["top_3_recall"] >= 0.9
        and ru["top_1_accuracy"] >= 0.25
        and ru["mrr"] > 0
        and ru["mean_expected_rank"] < 0
        and en["top_1_accuracy"] >= -1 / 12 - 1e-9
        and en["top_3_recall"] >= -1e-9
    )
    recommendation = (
        "strong candidate for production validation"
        if strong
        else "mixed tradeoff"
        if ru["top_1_accuracy"] > 0 or ru["top_3_recall"] > 0 or ru["mrr"] > 0
        else "no meaningful improvement"
    )
    return {"deltas": deltas, "recommendation": recommendation}


def model_markdown(report: dict[str, object]) -> str:
    lines = [
        f"# {report['configuration']['model']} — in-memory full-rank experiment",
        "",
        "```json",
        json.dumps(report["configuration"], indent=2),
        "```",
        "",
        "## Corpus",
        "",
        "```json",
        json.dumps(report["documents"], indent=2),
        "```",
        "",
        "## Full-rank diagnostics",
        "",
        "| ID | Lang | Query | Expected | Rank | Similarity | RR | Top-3 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["queries"]:
        query = row["query"].replace("|", "\\|")
        top = "; ".join(f"{item['filename']} ({item['similarity']:.4f})" for item in row["results"])
        lines.append(
            f"| {row['query_id']} | {row['language']} | {query} | "
            f"{row['expected_document']} | {row['expected_rank']} | "
            f"{row['score_of_expected_document']} | {row['reciprocal_rank']} | {top} |"
        )
    lines.extend(
        [
            "",
            "## EN/RU metrics, score distributions and negative-query results",
            "",
            "```json",
            json.dumps(report["metrics"], ensure_ascii=False, indent=2),
            "```",
            "",
            "Thresholds are report-only; similarity is not a probability.",
        ]
    )
    return "\n".join(lines) + "\n"


def comparison_markdown(reports: list[dict[str, object]]) -> str:
    comparison = compare_models(*reports)
    lines = [
        "# BGE vs multilingual E5",
        "",
        "Both models use the same hashed corpus and manifest. No database is used.",
        "",
        "| Metric | BGE EN | BGE RU | E5 EN | E5 RU |",
        "|---|---|---|---|---|",
    ]
    for metric in (
        "top_1_accuracy",
        "top_3_recall",
        "mrr",
        "mean_expected_rank",
        "median_expected_rank",
        "mean_relevant_similarity",
        "median_relevant_similarity",
        "min_relevant_similarity",
    ):
        values = [
            report["metrics"]["languages"][language][metric]
            for report in reports
            for language in ("en", "ru")
        ]
        lines.append(f"| {metric} | " + " | ".join(f"{value:.4f}" for value in values) + " |")
    lines.extend(
        [
            "",
            "## Candidate minus baseline deltas",
            "",
            "```json",
            json.dumps(comparison["deltas"], indent=2),
            "```",
            "",
            "## Recommendation",
            "",
            comparison["recommendation"],
            "",
            "Guidance only: 'strong' means RU Top-3 >=90%, Top-1 gain >=25 percentage points,",
            "better RU MRR/mean rank, at most one EN Top-1 miss lost, and no EN Top-3 loss.",
            "These are corpus-local diagnostics, not automatic production selection.",
            "Absolute similarities are not calibrated across models; compare ranks/recall.",
            "12F DB/Top-3-only outputs are preserved, not used as the full-rank baseline.",
        ]
    )
    for report in reports:
        lines.extend(["", model_markdown(report)])
    return "\n".join(lines)


def save_reports(reports: list[dict[str, object]], directory: Path) -> None:
    names = [report["configuration"]["model"].split("/")[-1] for report in reports]
    paths = [
        directory / f"{name}_comparison.{suffix}"
        for name in names
        for suffix in ("json", "csv", "md")
    ]
    paths.append(directory / "embedding_model_comparison.md")
    if any(path.exists() for path in paths):
        raise FileExistsError("Comparison outputs exist; choose a new output directory.")
    comparison = comparison_markdown(reports)
    directory.mkdir(parents=True, exist_ok=True)
    for name, report in zip(names, reports, strict=True):
        (directory / f"{name}_comparison.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        rows = []
        for row in report["queries"]:
            flat = {
                key: value for key, value in row.items() if key not in {"results", "full_ranking"}
            }
            for rank, item in enumerate(row["full_ranking"], 1):
                flat[f"rank_{rank}_document"] = item["filename"]
                flat[f"rank_{rank}_similarity"] = item["similarity"]
            rows.append(flat)
        with (directory / f"{name}_comparison.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (directory / f"{name}_comparison.md").write_text(model_markdown(report), encoding="utf-8")
    (directory / "embedding_model_comparison.md").write_text(comparison, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/retrieval_benchmark/manifest.jsonl")
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=Path("../docs/orion_retrieval_kb_12_files")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/retrieval_benchmark/results"))
    parser.add_argument("--bge-model-path", type=Path)
    parser.add_argument("--e5-model-path", type=Path)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Explicitly allow model-ID loads to download missing weights.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate corpus/manifest only.")
    args = parser.parse_args(argv)
    pairs = load_manifest(args.manifest)
    if len(pairs) != 14:
        raise ValueError("Use the unchanged 14-pair 12F manifest.")
    documents = load_corpus(args.corpus_dir, pairs)
    if args.dry_run:
        print(f"Validated {len(documents)} semantic documents, {len(pairs) * 2} EN/RU queries.")
        return
    reports = []
    for policy, local_path in zip(POLICIES, [args.bge_model_path, args.e5_model_path], strict=True):
        load_started = perf_counter()
        encoder = BenchmarkEncoder(policy, local_path, args.allow_download)
        load_ms = round((perf_counter() - load_started) * 1000, 3)
        report = run_model(
            policy,
            encoder,
            documents,
            pairs,
            hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        )
        report["configuration"]["source"] = str(local_path) if local_path else "model-id/cache"
        report["configuration"]["model_load_ms"] = load_ms
        report["configuration"]["runtime_versions"] = {
            name: version(name) for name in ("sentence-transformers", "torch", "transformers")
        }
        reports.append(report)
        del encoder
    save_reports(reports, args.output_dir)
    print(comparison_markdown(reports))


if __name__ == "__main__":
    main()
