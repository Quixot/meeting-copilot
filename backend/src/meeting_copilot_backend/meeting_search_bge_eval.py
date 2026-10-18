"""Development-only BGE meeting relevance calibration on observed fixtures."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from meeting_copilot_backend.meeting_search_abstention_eval import _development_detail
from meeting_copilot_backend.meeting_search_bge import MeetingCandidate
from meeting_copilot_backend.meeting_search_bge_dev_pairs import SUPPORTING_CHUNKS
from meeting_copilot_backend.meeting_search_eval_data import MEETINGS as M19A_MEETINGS
from meeting_copilot_backend.meeting_search_eval_data import QUERIES as M19A_QUERIES
from meeting_copilot_backend.meeting_search_m19b import (
    Encoder,
    _model,
    build_chunks,
    embed_passages,
    embed_query,
    rank_semantic,
)
from meeting_copilot_backend.meeting_search_m19b1_data import MEETINGS as M19B1_MEETINGS
from meeting_copilot_backend.meeting_search_m19b1_data import QUERIES as M19B1_QUERIES
from meeting_copilot_backend.meeting_search_m19b_data import MEETINGS as M19B_MEETINGS
from meeting_copilot_backend.meeting_search_m19b_data import QUERIES as M19B_QUERIES
from meeting_copilot_backend.relevance import LocalCrossEncoder, RelevanceConfig

DEV_DATASETS = (
    ("m19a_observed", M19A_MEETINGS, M19A_QUERIES),
    ("m19b_observed", M19B_MEETINGS, M19B_QUERIES),
    ("m19b1_observed", M19B1_MEETINGS, M19B1_QUERIES),
)
DISPUTED = frozenset({("m19b1_observed", "T49")})


def _bge_scorer() -> LocalCrossEncoder:
    path = Path(
        os.getenv("RELEVANCE_MODEL_PATH") or "~/.meeting-copilot/models/bge-reranker-v2-m3"
    ).expanduser()
    return LocalCrossEncoder(RelevanceConfig(model_path=path, local_only=True, device="cpu"))


def development_candidates(encoder: Encoder | None = None) -> list[dict]:
    """Rank only historical observed corpora; do not use future blind annotations."""
    encoder = encoder or _model()
    rows: list[dict] = []
    for dataset, meetings, queries in DEV_DATASETS:
        chunks = [
            chunk
            for meeting in meetings
            for chunk in build_chunks(meeting.key, _development_detail(meeting), "chunked")
        ]
        vectors = embed_passages(encoder, chunks)
        chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
        for query in queries:
            started = perf_counter()
            query_vector = embed_query(encoder, query.text)
            e5_embed_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            hits = rank_semantic(query_vector, chunks, vectors)
            e5_rank_ms = (perf_counter() - started) * 1000
            candidates = [
                MeetingCandidate(hit.meeting_key, rank, hit.chunk_id, chunk_map[hit.chunk_id].text)
                for rank, hit in enumerate(hits[:3], 1)
            ]
            rows.append(
                {
                    "dataset": dataset,
                    "id": query.key,
                    "language": query.language,
                    "kind": query.kind,
                    "query": query.text,
                    "relevant": list(query.relevant),
                    "disputed": (dataset, query.key) in DISPUTED,
                    "e5_found": [hit.meeting_key for hit in hits],
                    "e5_query_embedding_ms": round(e5_embed_ms, 3),
                    "e5_vector_ranking_ms": round(e5_rank_ms, 3),
                    "candidates": [asdict(candidate) for candidate in candidates],
                }
            )
    return rows


def score_development(rows: list[dict], scorer=None) -> dict:
    scorer = scorer or _bge_scorer()
    # Warmup is deliberately separate from measured per-query Top3 batches.
    started = perf_counter()
    scorer.score([("meeting search warmup", "meeting search warmup")])
    cold_startup_ms = (perf_counter() - started) * 1000
    for row in rows:
        pairs = [(row["query"], candidate["text"]) for candidate in row["candidates"]]
        started = perf_counter()
        top1_scores = scorer.score(pairs[:1])
        row["bge_top1_batch_ms"] = round((perf_counter() - started) * 1000, 3)
        if len(top1_scores) != 1:
            raise ValueError("BGE Top1 score count mismatch.")
        top1_score = float(top1_scores[0])
        if not math.isfinite(top1_score):
            raise ValueError("BGE Top1 score must be finite.")
        row["candidates"][0]["bge_top1_score"] = top1_score
        started = perf_counter()
        scores = [float(value) for value in scorer.score(pairs)]
        row["bge_batch_ms"] = round((perf_counter() - started) * 1000, 3)
        if len(scores) != len(pairs) or not all(math.isfinite(score) for score in scores):
            raise ValueError("BGE development scores must be finite and match candidates.")
        for candidate, score in zip(row["candidates"], scores, strict=True):
            candidate["bge_score"] = score
            # Meeting-level label is audited against actual chunk text before pair calibration.
            candidate["meeting_relevant"] = candidate["meeting_key"] in row["relevant"]
        if "e5_query_embedding_ms" in row and "e5_vector_ranking_ms" in row:
            e5_ms = row["e5_query_embedding_ms"] + row["e5_vector_ranking_ms"]
            row["top1_query_total_ms"] = round(e5_ms + row["bge_top1_batch_ms"], 3)
            row["top3_query_total_ms"] = round(e5_ms + row["bge_batch_ms"], 3)
    return {"cold_startup_plus_warmup_ms": round(cold_startup_ms, 3), "queries": rows}


def score_supporting_pairs(scorer=None) -> list[dict]:
    """Score manually selected passage evidence, separate from E5-selected candidates."""
    scorer = scorer or _bge_scorer()
    chunk_map = {
        chunk.chunk_id: chunk
        for meeting in M19B1_MEETINGS
        for chunk in build_chunks(meeting.key, _development_detail(meeting), "chunked")
    }
    queries = {query.key: query for query in M19B1_QUERIES if query.relevant}
    if set(queries) != set(SUPPORTING_CHUNKS):
        raise ValueError("Curated supporting pairs must cover every M19B.1 answerable query.")
    rows = []
    for key, chunk_id in SUPPORTING_CHUNKS.items():
        query = queries[key]
        chunk = chunk_map[chunk_id]
        if chunk.meeting_key not in query.relevant:
            raise ValueError("Supporting chunk belongs to an unrelated meeting.")
        rows.append(
            {
                "id": key,
                "language": query.language,
                "kind": query.kind,
                "query": query.text,
                "chunk_id": chunk_id,
                "text": chunk.text,
            }
        )
    scorer.score([("meeting search warmup", "meeting search warmup")])
    for start in range(0, len(rows), 3):
        batch = rows[start : start + 3]
        scores = scorer.score([(row["query"], row["text"]) for row in batch])
        if len(scores) != len(batch):
            raise ValueError("Supporting-pair score count mismatch.")
        for row, score in zip(batch, scores, strict=True):
            row["bge_score"] = float(score)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "pair-audit"), default="development")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = (
        score_development(development_candidates())
        if args.phase == "development"
        else {"supporting_pairs": score_supporting_pairs()}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.phase == "development":
        print(f"Development queries: {len(report['queries'])}")
        print(f"Cold startup plus warmup: {report['cold_startup_plus_warmup_ms']:.1f} ms")
    else:
        print(f"Audited supporting pairs: {len(report['supporting_pairs'])}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
