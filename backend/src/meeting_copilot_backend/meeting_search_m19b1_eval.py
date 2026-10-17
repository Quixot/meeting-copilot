"""One-shot blind M19B.1 abstention validation on an explicit empty *_test DB."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from meeting_copilot_backend.embedding_profiles import E5_PROFILE
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    ArtifactUtterance,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import MeetingHistoryRepository
from meeting_copilot_backend.meeting_models import Meeting
from meeting_copilot_backend.meeting_search_abstention import (
    AbstentionPolicy,
    grouped_gate_metrics,
    semantic_relevance_decision,
)
from meeting_copilot_backend.meeting_search_eval import require_evaluation_database
from meeting_copilot_backend.meeting_search_eval_data import MEETINGS as M19A_MEETINGS
from meeting_copilot_backend.meeting_search_eval_data import QUERIES as M19A_QUERIES
from meeting_copilot_backend.meeting_search_m19b import (
    Encoder,
    MeetingChunk,
    SemanticHit,
    _model,
    build_chunks,
    embed_passages,
    embed_query,
    rank_semantic,
)
from meeting_copilot_backend.meeting_search_m19b1_data import MEETINGS, QUERIES
from meeting_copilot_backend.meeting_search_m19b_data import MEETINGS as M19B_MEETINGS
from meeting_copilot_backend.meeting_search_m19b_data import QUERIES as M19B_QUERIES

SESSION_PREFIX = "m19b1-eval-"
MANIFEST_PATH = Path(__file__).with_name("meeting_search_m19b1_manifest.json")
SOURCE_PATH = Path(__file__).with_name("meeting_search_m19b1_data.py")
POLICY_PATH = Path(__file__).with_name("meeting_search_abstention_policy.json")
TOP_K = 10


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def validate_freeze() -> tuple[dict, dict, AbstentionPolicy]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    policy_data = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    payload = {key: value for key, value in policy_data.items() if key != "policy_sha256"}
    policy_sha = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    corpus_bytes = canonical_bytes(
        {
            "meetings": [asdict(meeting) for meeting in MEETINGS],
            "queries": [asdict(query) for query in QUERIES],
        }
    )
    keys = {meeting.key for meeting in MEETINGS}
    query_keys = {query.key for query in QUERIES}
    categories = {query.kind for query in QUERIES}
    required = {
        "exact_lexical",
        "paraphrase",
        "morphology",
        "cross_language",
        "transcript_only",
        "artifact_summary",
        "decision",
        "action_item",
        "owner_due",
        "unresolved_question",
        "ambiguous_overlap",
        "no_answer",
        "no_answer_hard",
    }
    previous_text = {query.text for query in (*M19A_QUERIES, *M19B_QUERIES)}
    previous_utterances = {
        text for meeting in (*M19A_MEETINGS, *M19B_MEETINGS) for text in meeting.transcript
    }
    if (
        policy_sha != policy_data["policy_sha256"]
        or policy_sha != manifest["frozen_policy_sha256"]
        or policy_data["model_id"] != E5_PROFILE.model_id
        or policy_data["vector_space_id"] != E5_PROFILE.space_id
        or policy_data["representation"] != "chunked"
        or policy_data["top_k"] != TOP_K
        or policy_data["gate"] != "top_meeting_best_chunk_cosine"
        or policy_data["rule"] != "top1_score >= top1_threshold"
        or policy_data["minimum_margin"] is not None
        or len(MEETINGS) != manifest["meeting_count"]
        or len(QUERIES) != manifest["query_count"]
        or len(keys) != len(MEETINGS)
        or len(query_keys) != len(QUERIES)
        or any(not set(query.relevant) <= keys for query in QUERIES)
        or sum(bool(query.relevant) for query in QUERIES) != manifest["answerable_count"]
        or sum(not query.relevant for query in QUERIES) != manifest["no_answer_count"]
        or sum(query.kind == "no_answer_hard" for query in QUERIES)
        != manifest["hard_negative_count"]
        or not required <= categories
        or {meeting.language for meeting in MEETINGS} != {"en", "ru"}
        or {query.language for query in QUERIES} != {"en", "ru"}
        or any(query.text in previous_text for query in QUERIES)
        or any(text in previous_utterances for meeting in MEETINGS for text in meeting.transcript)
        or hashlib.sha256(corpus_bytes).hexdigest() != manifest["dataset_sha256"]
        or hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest() != manifest["source_sha256"]
    ):
        raise ValueError("M19B.1 blind dataset or abstention policy changed after freeze.")
    return manifest, policy_data, AbstentionPolicy(policy_data["top1_threshold"])


async def _load_corpus(repository: MeetingHistoryRepository) -> dict[str, UUID]:
    identities: dict[str, UUID] = {}
    baseline = datetime(2026, 3, 1, 9, tzinfo=timezone.utc)
    for index, meeting in enumerate(MEETINGS):
        ended_at = baseline + timedelta(hours=index)
        session_id = f"{SESSION_PREFIX}{meeting.key}"
        record = await repository.finalize(
            session_id,
            ended_at - timedelta(minutes=30),
            ended_at,
            [
                ArtifactUtterance(source="microphone" if offset % 2 == 0 else "system", text=text)
                for offset, text in enumerate(meeting.transcript)
            ],
            generate_artifact=True,
        )
        if not record.created:
            raise ValueError("M19B.1 evaluation session already exists.")
        await repository.store_artifact(
            record.id,
            session_id,
            MeetingArtifact(
                summary=meeting.summary,
                decisions=[ArtifactTextItem(text=text) for text in meeting.decisions],
                action_items=[
                    ArtifactActionItem(text=text, owner=owner, due=due)
                    for text, owner, due in meeting.actions
                ],
                unresolved_questions=[ArtifactTextItem(text=text) for text in meeting.questions],
            ),
        )
        identities[meeting.key] = record.id
    return identities


def _failure(
    query, found: list[str], accepted: bool, strategy: str, top_kind: str | None
) -> str | None:
    if not query.relevant:
        if not accepted:
            return None
        return (
            "hard-negative topical confusion"
            if query.kind == "no_answer_hard"
            else ("unsupported false positive")
        )
    if strategy == "lexical":
        if not found:
            return "lexical mismatch"
        return None if found[0] in query.relevant else "lexical ranking error"
    if strategy == "gated_semantic" and not accepted:
        return "relevance-gate false negative"
    if found and found[0] in query.relevant:
        return None
    if query.kind == "morphology":
        return "morphology"
    if query.kind == "cross_language":
        return "cross-language mismatch"
    if query.kind == "exact_lexical":
        return "exact identifier weakness"
    if query.kind == "transcript_only" and top_kind != "transcript":
        return "representation miss"
    return "semantic wrong-meeting ranking"


def _result_row(
    query,
    hits: list[SemanticHit],
    found: list[str],
    accepted: bool,
    latency: dict[str, float],
    chunks: dict[str, MeetingChunk],
    gate_reason: str,
    strategy: str,
) -> dict:
    top = hits[0] if hits else None
    return {
        "id": query.key,
        "query": query.text,
        "language": query.language,
        "kind": query.kind,
        "relevant": list(query.relevant),
        "found": found,
        "accepted": accepted,
        "gate_reason": gate_reason,
        "top1_score": round(top.score, 6) if top else None,
        "top2_score": round(hits[1].score, 6) if len(hits) > 1 else None,
        "margin": round(top.score - hits[1].score, 6) if len(hits) > 1 else None,
        "best_chunk_id": top.chunk_id if top else None,
        "best_chunk_kind": top.chunk_kind if top else None,
        "best_chunk_text": chunks[top.chunk_id].text if top else None,
        "ungated_rank": next(
            (rank for rank, hit in enumerate(hits, 1) if hit.meeting_key in query.relevant), None
        ),
        "failure_category": _failure(
            query, found, accepted, strategy, top.chunk_kind if top else None
        ),
        "latency_components_ms": {key: round(value, 3) for key, value in latency.items()},
        "latency_ms": round(latency["total_ms"], 3),
        "ranking": [
            {
                "meeting_key": hit.meeting_key,
                "rank": rank,
                "score": round(hit.score, 6),
                "best_chunk_id": hit.chunk_id,
            }
            for rank, hit in enumerate(hits, 1)
        ],
    }


def _summarize(rows: list[dict]) -> dict:
    summary = grouped_gate_metrics(rows)
    components = sorted({key for row in rows for key in row["latency_components_ms"]})
    summary["mean_latency_components_ms"] = {
        key: round(sum(row["latency_components_ms"].get(key, 0) for row in rows) / len(rows), 3)
        for key in components
    }
    summary["queries"] = rows
    return summary


async def evaluate(url: str, encoder: Encoder | None = None) -> dict:
    manifest, policy_data, policy = validate_freeze()
    require_evaluation_database(url)
    engine = create_async_engine(url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository = MeetingHistoryRepository(sessions)
    may_have_written = False
    try:
        async with sessions() as session:
            existing = await session.scalar(select(func.count()).select_from(Meeting))
        if existing:
            raise ValueError("M19B.1 requires an otherwise empty, dedicated *_test DB.")
        may_have_written = True
        identities = await _load_corpus(repository)
        reverse = {identity: key for key, identity in identities.items()}
        chunks: list[MeetingChunk] = []
        for key, identity in identities.items():
            detail = await repository.get_meeting(identity)
            assert detail is not None
            chunks.extend(build_chunks(key, detail, "chunked"))
        by_chunk_id = {chunk.chunk_id: chunk for chunk in chunks}
        active_encoder = encoder or _model()
        started = perf_counter()
        vectors = embed_passages(active_encoder, chunks)
        index_ms = (perf_counter() - started) * 1000
        rows: dict[str, list[dict]] = {
            name: [] for name in ("lexical", "semantic", "gated_semantic")
        }
        for query in QUERIES:
            started = perf_counter()
            lexical = [
                reverse[item.id] for item in await repository.search_meetings(query.text, TOP_K, 0)
            ]
            lexical_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            query_vector = embed_query(active_encoder, query.text)
            embedding_ms = (perf_counter() - started) * 1000
            started = perf_counter()
            hits = rank_semantic(query_vector, chunks, vectors)
            ranking_ms = (perf_counter() - started) * 1000
            semantic = [hit.meeting_key for hit in hits]
            started = perf_counter()
            decision = semantic_relevance_decision(hits, policy)
            gate_ms = (perf_counter() - started) * 1000
            gated = semantic if decision.accepted else []
            rows["lexical"].append(
                _result_row(
                    query,
                    [],
                    lexical,
                    bool(lexical),
                    {"db_ms": lexical_ms, "total_ms": lexical_ms},
                    by_chunk_id,
                    "lexical",
                    "lexical",
                )
            )
            rows["semantic"].append(
                _result_row(
                    query,
                    hits,
                    semantic,
                    bool(hits),
                    {
                        "embedding_ms": embedding_ms,
                        "ranking_ms": ranking_ms,
                        "total_ms": embedding_ms + ranking_ms,
                    },
                    by_chunk_id,
                    "ungated",
                    "semantic",
                )
            )
            rows["gated_semantic"].append(
                _result_row(
                    query,
                    hits,
                    gated,
                    decision.accepted,
                    {
                        "embedding_ms": embedding_ms,
                        "ranking_ms": ranking_ms,
                        "gate_ms": gate_ms,
                        "total_ms": embedding_ms + ranking_ms + gate_ms,
                    },
                    by_chunk_id,
                    decision.reason,
                    "gated_semantic",
                )
            )
        return {
            "dataset_version": manifest["version"],
            "dataset_sha256": manifest["dataset_sha256"],
            "policy_version": policy_data["version"],
            "policy_sha256": policy_data["policy_sha256"],
            "policy": policy_data,
            "model": E5_PROFILE.model_id,
            "vector_space_id": E5_PROFILE.space_id,
            "representation": "chunked persisted artifact plus accepted raw transcript",
            "corpus_count": len(MEETINGS),
            "query_count": len(QUERIES),
            "corpus_vector_count": len(chunks),
            "average_chunks_per_meeting": len(chunks) / len(MEETINGS),
            "index_embedding_ms": round(index_ms, 3),
            "strategies": {name: _summarize(value) for name, value in rows.items()},
            "db_mutations": (
                "Inserted 30 prefixed meetings, utterances, artifacts in the dedicated *_test DB; "
                "deleted prefixed meetings and cascades in finally. "
                "No schema or KB vectors changed."
            ),
        }
    finally:
        try:
            if may_have_written:
                async with sessions() as session, session.begin():
                    await session.execute(
                        delete(Meeting).where(Meeting.session_id.like(f"{SESSION_PREFIX}%"))
                    )
        finally:
            await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = require_evaluation_database(os.getenv("KB_TEST_DATABASE_URL"))
    report = asyncio.run(evaluate(url))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {name: result["overall"] for name, result in report["strategies"].items()}, indent=2
        )
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
