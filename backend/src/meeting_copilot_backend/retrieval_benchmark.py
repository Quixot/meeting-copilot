"""Read-only EN/RU measurement using the unchanged production retrieval service."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from meeting_copilot_backend.embeddings import (
    QUERY_PREFIX,
    EmbeddingService,
    SentenceTransformerEmbedder,
)
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk
from meeting_copilot_backend.knowledge_schemas import SearchResult
from meeting_copilot_backend.retrieval import RetrievalService

MODEL = "BAAI/bge-small-en-v1.5"
SCORE_SEMANTICS = "cosine_similarity = 1 - cosine_distance; higher is better"


class QueryPair(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_id: str = Field(min_length=1)
    expected_document: str | None
    en: str = Field(min_length=1)
    ru: str = Field(min_length=1)


def load_manifest(path: Path) -> list[QueryPair]:
    pairs = []
    ids: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            pair = QueryPair.model_validate_json(line)
            if pair.query_id in ids:
                raise ValueError("duplicate query_id")
            if pair.expected_document is not None and not pair.expected_document:
                raise ValueError("expected_document must be a filename or null")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        ids.add(pair.query_id)
        pairs.append(pair)
    if not pairs:
        raise ValueError("Benchmark manifest is empty.")
    return pairs


def measure_query(
    pair: QueryPair, language: Literal["en", "ru"], results: list[SearchResult]
) -> dict[str, object]:
    expected = pair.expected_document
    rank = next(
        (index for index, result in enumerate(results[:3], 1) if result.filename == expected),
        None,
    )
    row = {
        "query_id": pair.query_id,
        "language": language,
        "query": getattr(pair, language),
        "expected_document": expected,
        "expected_at_rank_1": rank == 1 if expected is not None else None,
        "expected_in_top_3": rank is not None if expected is not None else None,
        "expected_rank": rank,
        "score_of_expected_document": results[rank - 1].similarity if rank else None,
        "results": [result.model_dump(mode="json") for result in results[:3]],
    }
    for index in range(1, 4):
        result = results[index - 1] if index <= len(results) else None
        row[f"rank_{index}_document"] = result.filename if result else None
        row[f"rank_{index}_similarity"] = result.similarity if result else None
    return row


def aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    metrics = {}
    for language in ("en", "ru"):
        positives = [
            row for row in rows if row["language"] == language and row["expected_document"]
        ]
        scores = [
            row["score_of_expected_document"]
            for row in positives
            if row["score_of_expected_document"] is not None
        ]
        ranks = [row["expected_rank"] for row in positives if row["expected_rank"] is not None]
        metrics[language] = {
            "positive_count": len(positives),
            "top_1_accuracy": mean(row["expected_at_rank_1"] for row in positives)
            if positives
            else None,
            "top_3_recall": mean(row["expected_in_top_3"] for row in positives)
            if positives
            else None,
            "mean_rank_found_in_top_3": mean(ranks) if ranks else None,
            "mean_relevant_similarity": mean(scores) if scores else None,
            "min_relevant_similarity": min(scores) if scores else None,
            "median_relevant_similarity": median(scores) if scores else None,
            "positive_relevant_similarities": scores,
        }
    pairs: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        if row["expected_document"]:
            pairs.setdefault(row["query_id"], {})[row["language"]] = row
    if any(set(pair) != {"en", "ru"} for pair in pairs.values()):
        raise ValueError("Positive queries must have both EN and RU results.")
    consistency = {
        name: mean(all(row[key] for row in pair.values()) for pair in pairs.values())
        if pairs
        else None
        for name, key in (("both_top_1", "expected_at_rank_1"), ("both_top_3", "expected_in_top_3"))
    }
    positive_scores = [
        row["score_of_expected_document"]
        for row in rows
        if row["expected_document"] and row["score_of_expected_document"] is not None
    ]
    negatives = [row for row in rows if row["expected_document"] is None]
    negative_scores = [
        row["rank_1_similarity"] for row in negatives if row["rank_1_similarity"] is not None
    ]
    low = min(positive_scores) if positive_scores else None
    high = max(negative_scores) if negative_scores else None
    separated = low is not None and high is not None and high < low
    complete = all(row["expected_in_top_3"] for row in rows if row["expected_document"])
    complete = bool(positive_scores) and complete and len(negative_scores) == len(negatives)
    return {
        "languages": metrics,
        "pair_consistency": consistency,
        "negative_queries": negatives,
        "threshold_analysis": {
            "lowest_positive_relevant_similarity": low,
            "highest_negative_top_1_similarity": high,
            "observed_scores_separated": separated,
            "complete_observations": complete,
            "separation_margin": low - high if separated else None,
            "experimental_candidate_threshold": (low + high) / 2
            if separated and complete
            else None,
            "report_only": True,
        },
    }


def verify_corpus(documents: list[dict[str, object]], pairs: list[QueryPair]) -> None:
    expected = {pair.expected_document for pair in pairs if pair.expected_document}
    filenames = [document["filename"] for document in documents]
    missing = expected - set(filenames)
    extras = set(filenames) - expected
    if missing or extras or len(filenames) != len(expected):
        raise ValueError(
            "Require exactly one ready copy of each benchmark document. "
            f"Missing={sorted(missing)}; "
            f"unrelated={sorted(extras)}; ready count={len(filenames)}. No data was modified."
        )
    if any(not document["chunk_count"] for document in documents):
        raise ValueError("Required ready documents must have indexed chunks.")


async def run_queries(
    pairs: list[QueryPair], service: RetrievalService, session: AsyncSession
) -> list[dict[str, object]]:
    rows = []
    for pair in pairs:
        for language in ("en", "ru"):
            started = perf_counter()
            results = await service.search(getattr(pair, language), 3, session)
            row = measure_query(pair, language, results)
            row["latency_ms"] = round((perf_counter() - started) * 1000, 3)
            rows.append(row)
    return rows


async def run_benchmark(pairs: list[QueryPair], manifest: Path) -> dict[str, object]:
    config = KnowledgeConfig()
    if config.embedding_model != MODEL or config.embedding_dimensions != 384:
        raise ValueError("This benchmark requires the existing BGE-small model and 384 dimensions.")
    engine = create_async_engine(config.database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    service = RetrievalService(EmbeddingService(SentenceTransformerEmbedder(config)))
    try:
        async with sessions() as session, session.begin():
            # One consistent read-only snapshot; each search remains an independent query.
            await session.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            statement = (
                select(
                    Document.id,
                    Document.filename,
                    Document.sha256,
                    func.count(DocumentChunk.id).label("chunk_count"),
                )
                .outerjoin(DocumentChunk)
                .where(Document.status == "ready")
                .group_by(Document.id)
                .order_by(Document.filename, Document.id)
            )
            documents = [dict(row) for row in (await session.execute(statement)).mappings()]
            verify_corpus(documents, pairs)
            rows = await run_queries(pairs, service, session)
    finally:
        await engine.dispose()
    return {
        "schema_version": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "model": config.embedding_model,
            "local_model_path": str(config.embedding_model_path)
            if config.embedding_model_path
            else None,
            "dimensions": config.embedding_dimensions,
            "normalize_embeddings": True,
            "query_prefix": QUERY_PREFIX,
            "limit": 3,
            "score_semantics": SCORE_SEMANTICS,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        },
        "documents": [{**doc, "id": str(doc["id"])} for doc in documents],
        "queries": rows,
        "metrics": aggregate(rows),
    }


def format_report(report: dict[str, object]) -> str:
    lines = [
        "# Isolated EN/RU retrieval benchmark",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(report["configuration"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Per-query results",
        "",
        "| Query | Language | Query text | Expected | "
        "Top 3: filename (similarity) | Top-1 | Top-3 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["queries"]:
        ranked = "; ".join(
            f"{result['filename']} ({result['similarity']:.4f})" for result in row["results"]
        )
        query = row["query"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['query_id']} | {row['language']} | {query} | {row['expected_document']} | "
            f"{ranked} | {row['expected_at_rank_1']} | {row['expected_in_top_3']} |"
        )
    metrics = report["metrics"]
    for language, values in metrics["languages"].items():
        lines.extend(
            [
                "",
                f"## {language.upper()} metrics / positive score distribution",
                "",
                "```json",
                json.dumps(values, indent=2),
                "```",
            ]
        )
    lines.extend(
        [
            "",
            "## EN/RU pair comparison",
            "",
            "```json",
            json.dumps(metrics["pair_consistency"], indent=2),
            "```",
            "",
            "## Negative score distribution",
            "",
        ]
    )
    for row in metrics["negative_queries"]:
        lines.append(
            f"- {row['query_id']} {row['language']}: {row['rank_1_document']} "
            f"similarity={row['rank_1_similarity']}"
        )
    analysis = metrics["threshold_analysis"]
    lines.extend(
        [
            "",
            "## Threshold separation (report only)",
            "",
            "```json",
            json.dumps(analysis, indent=2),
            "```",
            "",
            "## Conclusion",
            "",
        ]
    )
    if analysis["experimental_candidate_threshold"] is not None:
        lines.append(
            "Observed scores separate on this small corpus only. The midpoint is an "
            "experimental candidate, not a production recommendation."
        )
    elif analysis["observed_scores_separated"]:
        lines.append(
            "Found scores separate, but missing results prevent a global threshold recommendation."
        )
    else:
        lines.append(
            "Scores overlap or observations are insufficient: this benchmark does not "
            "support a simple global cosine threshold."
        )
    lines.append(
        "Compare EN/RU Top-1 and Top-3 metrics above; this small synthetic dataset "
        "alone cannot establish general multilingual adequacy. Mean rank and relevant "
        "score statistics include only expected results found in Top-3; misses remain "
        "in accuracy/recall denominators. Similarity is not a probability."
    )
    return "\n".join(lines) + "\n"


def save_report(report: dict[str, object], output_dir: Path) -> None:
    stem = "bge-small-en-v1.5"
    paths = [
        output_dir / f"{stem}_{suffix}" for suffix in ("results.json", "results.csv", "report.md")
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError("Benchmark outputs exist; choose a new output directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths[0].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = [
        {key: value for key, value in row.items() if key != "results"} for row in report["queries"]
    ]
    with paths[1].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    paths[2].write_text(format_report(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/retrieval_benchmark/manifest.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/retrieval_benchmark/results"))
    args = parser.parse_args(argv)
    pairs = load_manifest(args.manifest)
    report = asyncio.run(run_benchmark(pairs, args.manifest))
    save_report(report, args.output_dir)
    print(format_report(report))


if __name__ == "__main__":
    main()
