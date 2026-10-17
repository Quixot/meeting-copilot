"""Evaluation-only multilingual meeting search; no production search wiring."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from meeting_copilot_backend.embedding_profiles import E5_PROFILE
from meeting_copilot_backend.embeddings import SentenceTransformerEmbedder
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    ArtifactUtterance,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import MeetingDetail, MeetingHistoryRepository
from meeting_copilot_backend.meeting_models import Meeting
from meeting_copilot_backend.meeting_search_eval import metrics, require_evaluation_database
from meeting_copilot_backend.meeting_search_eval_data import EvalMeeting, EvalQuery
from meeting_copilot_backend.meeting_search_m19b_data import MEETINGS, QUERIES

Representation = Literal["artifact", "chunked"]
SESSION_PREFIX = "m19b-eval-"
TOP_K = 10
RRF_K = 60
ARTIFACT_CHARS = 400
ARTIFACT_ONLY_CHARS = 800
TRANSCRIPT_CHARS = 400
MAX_TRANSCRIPT_UTTERANCES = 32
MANIFEST_PATH = Path(__file__).with_name("meeting_search_m19b_manifest.json")
SOURCE_PATH = Path(__file__).with_name("meeting_search_m19b_data.py")


class Encoder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class MeetingChunk:
    meeting_key: str
    chunk_id: str
    kind: str
    text: str


@dataclass(frozen=True)
class SemanticHit:
    meeting_key: str
    score: float
    chunk_id: str
    chunk_kind: str


def fixture_bytes() -> bytes:
    return json.dumps(
        {
            "meetings": [asdict(item) for item in MEETINGS],
            "queries": [asdict(item) for item in QUERIES],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def validate_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    keys = [meeting.key for meeting in MEETINGS]
    query_keys = [query.key for query in QUERIES]
    categories = {query.kind for query in QUERIES}
    required = {
        "exact_lexical",
        "paraphrase",
        "morphology",
        "cross_language",
        "multi_term",
        "transcript_only",
        "artifact_summary",
        "decision",
        "action_item",
        "owner_due",
        "unresolved_question",
        "ambiguous_overlap",
        "no_answer",
    }
    if (
        len(MEETINGS) != manifest["meeting_count"]
        or len(QUERIES) != manifest["query_count"]
        or len(set(keys)) != len(keys)
        or len(set(query_keys)) != len(query_keys)
        or any(not set(query.relevant) <= set(keys) for query in QUERIES)
        or any((query.kind == "no_answer") != (not query.relevant) for query in QUERIES)
        or not required <= categories
        or {meeting.language for meeting in MEETINGS} != {"en", "ru"}
        or {query.language for query in QUERIES} != {"en", "ru"}
        or hashlib.sha256(fixture_bytes()).hexdigest() != manifest["dataset_sha256"]
        or hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest() != manifest["source_sha256"]
    ):
        raise ValueError("M19B held-out dataset or manifest changed after freeze.")
    return manifest


def _artifact_lines(detail: MeetingDetail) -> list[str]:
    artifact = detail.artifact
    if artifact is None:
        return []
    lines = [f"Summary: {artifact.summary}"]
    lines.extend(f"Decision: {item.text}" for item in artifact.decisions)
    lines.extend(
        "Action: "
        + " ".join(
            part
            for part in (
                item.text,
                f"Owner: {item.owner}" if item.owner else "",
                f"Due: {item.due}" if item.due else "",
            )
            if part
        )
        for item in artifact.action_items
    )
    lines.extend(f"Unresolved question: {item.text}" for item in artifact.unresolved_questions)
    return lines


def _windows(value: str, limit: int) -> list[str]:
    """Hard character windows; no text is allowed past the representation limit."""
    return [value[start : start + limit] for start in range(0, len(value), limit)]


def build_chunks(
    key: str, detail: MeetingDetail, representation: Representation
) -> list[MeetingChunk]:
    lines = _artifact_lines(detail)
    if representation == "artifact":
        text = "\n".join(lines)[:ARTIFACT_ONLY_CHARS]
        return [MeetingChunk(key, f"{key}:artifact:0", "artifact", text)] if text else []
    if representation != "chunked":
        raise ValueError(f"Unknown representation: {representation}")
    chunks: list[MeetingChunk] = []
    for index, line in enumerate(lines):
        for window, text in enumerate(_windows(line, ARTIFACT_CHARS)):
            chunks.append(MeetingChunk(key, f"{key}:artifact:{index}:{window}", "artifact", text))
    for index, utterance in enumerate(detail.transcript[:MAX_TRANSCRIPT_UTTERANCES]):
        for window, text in enumerate(_windows(utterance.text.strip(), TRANSCRIPT_CHARS)):
            chunks.append(
                MeetingChunk(key, f"{key}:transcript:{index}:{window}", "transcript", text)
            )
    return chunks


def normalized(vector: list[float]) -> list[float]:
    if not vector or not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding must contain finite values.")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise ValueError("Embedding must be nonzero.")
    return [value / norm for value in vector]


def embed_passages(encoder: Encoder, chunks: list[MeetingChunk]) -> list[list[float]]:
    vectors = encoder.embed([E5_PROFILE.document_prefix + chunk.text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise ValueError("Passage embedding count differs from chunk count.")
    return [normalized(vector) for vector in vectors]


def embed_query(encoder: Encoder, query: str) -> list[float]:
    vectors = encoder.embed([E5_PROFILE.query_prefix + query])
    if len(vectors) != 1:
        raise ValueError("Query encoder must return exactly one vector.")
    return normalized(vectors[0])


def rank_semantic(
    query_vector: list[float],
    chunks: list[MeetingChunk],
    vectors: list[list[float]],
    limit: int = TOP_K,
) -> list[SemanticHit]:
    if len(chunks) != len(vectors):
        raise ValueError("Chunk/vector count mismatch.")
    best: dict[str, SemanticHit] = {}
    for chunk, vector in zip(chunks, vectors, strict=True):
        if len(query_vector) != len(vector):
            raise ValueError("Query/passage dimension mismatch.")
        score = sum(a * b for a, b in zip(query_vector, vector, strict=True))
        hit = SemanticHit(chunk.meeting_key, score, chunk.chunk_id, chunk.kind)
        previous = best.get(chunk.meeting_key)
        if previous is None or (-hit.score, hit.chunk_id) < (-previous.score, previous.chunk_id):
            best[chunk.meeting_key] = hit
    return sorted(best.values(), key=lambda hit: (-hit.score, hit.meeting_key))[:limit]


def rrf(lexical: list[str], semantic: list[str], limit: int = TOP_K) -> list[dict]:
    scores: dict[str, float] = {}
    for ranking in (lexical, semantic):
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
    return [
        {
            "meeting_key": key,
            "rrf_score": score,
            "lexical_rank": lexical.index(key) + 1 if key in lexical else None,
            "semantic_rank": semantic.index(key) + 1 if key in semantic else None,
        }
        for key, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def classify_failure(
    query: EvalQuery,
    strategy: str,
    found: list[str],
    lexical: list[str],
    semantic: list[str],
    matching_chunk_kinds: list[str],
) -> str | None:
    if not query.relevant:
        return "no-answer false positive" if found else None
    if found and found[0] in query.relevant:
        return None
    if strategy == "lexical":
        return "morphology" if query.kind == "morphology" else "lexical mismatch"
    if not set(query.relevant) & set(found):
        if query.kind == "exact_lexical":
            return "exact identifier weakness"
        if query.kind == "transcript_only" and "transcript" not in matching_chunk_kinds:
            return "insufficient representation / missing transcript portion"
        return "semantic false positive"
    if strategy == "hybrid":
        if (
            lexical
            and lexical[0] not in query.relevant
            and semantic
            and semantic[0] in query.relevant
        ):
            return "hybrid lexical dominance"
        if (
            semantic
            and semantic[0] not in query.relevant
            and lexical
            and lexical[0] in query.relevant
        ):
            return "hybrid semantic dominance"
    if query.kind == "ambiguous_overlap":
        return "semantic confusion between similar meetings"
    return "ranking error"


def _row(
    query: EvalQuery,
    strategy: str,
    found: list[str],
    latency: dict[str, float],
    lexical: list[str],
    semantic: list[str],
    matching_chunk_kinds: list[str],
    diagnostics: list[dict],
) -> dict:
    ranks = [found.index(key) + 1 for key in query.relevant if key in found]
    return {
        "id": query.key,
        "language": query.language,
        "kind": query.kind,
        "query": query.text,
        "relevant": list(query.relevant),
        "found": found,
        "first_relevant_rank": min(ranks) if ranks else None,
        "latency_ms": round(latency["total_ms"], 3),
        "latency_components_ms": {key: round(value, 3) for key, value in latency.items()},
        "failure_category": classify_failure(
            query, strategy, found, lexical, semantic, matching_chunk_kinds
        ),
        "ranking": diagnostics,
    }


def summarize(rows: list[dict]) -> dict:
    components = sorted({key for row in rows for key in row["latency_components_ms"]})
    return {
        "overall": metrics(rows),
        "by_language": {
            language: metrics([row for row in rows if row["language"] == language])
            for language in ("en", "ru")
        },
        "by_category": {
            kind: metrics([row for row in rows if row["kind"] == kind])
            for kind in sorted({row["kind"] for row in rows})
        },
        "mean_latency_components_ms": {
            component: round(
                sum(row["latency_components_ms"].get(component, 0) for row in rows) / len(rows),
                3,
            )
            for component in components
        },
        "queries": rows,
    }


async def _clear_eval_rows(sessions: async_sessionmaker) -> None:
    async with sessions() as session, session.begin():
        await session.execute(delete(Meeting).where(Meeting.session_id.like(f"{SESSION_PREFIX}%")))


async def _load_corpus(
    repository: MeetingHistoryRepository, corpus: tuple[EvalMeeting, ...]
) -> dict[str, UUID]:
    identities: dict[str, UUID] = {}
    baseline = datetime(2026, 2, 1, 9, tzinfo=timezone.utc)
    for index, item in enumerate(corpus):
        ended_at = baseline + timedelta(hours=index)
        session_id = f"{SESSION_PREFIX}{item.key}"
        record = await repository.finalize(
            session_id,
            ended_at - timedelta(minutes=30),
            ended_at,
            [
                ArtifactUtterance(source="microphone" if offset % 2 == 0 else "system", text=text)
                for offset, text in enumerate(item.transcript)
            ],
            generate_artifact=True,
        )
        if not record.created:
            raise ValueError("M19B evaluation session already exists.")
        await repository.store_artifact(
            record.id,
            session_id,
            MeetingArtifact(
                summary=item.summary,
                decisions=[ArtifactTextItem(text=value) for value in item.decisions],
                action_items=[
                    ArtifactActionItem(text=value, owner=owner, due=due)
                    for value, owner, due in item.actions
                ],
                unresolved_questions=[ArtifactTextItem(text=value) for value in item.questions],
            ),
        )
        identities[item.key] = record.id
    return identities


def _model() -> SentenceTransformerEmbedder:
    path = Path(
        os.getenv("EMBEDDING_MODEL_PATH") or "~/.meeting-copilot/models/multilingual-e5-small"
    )
    config = KnowledgeConfig(
        embedding_model=E5_PROFILE.model_id,
        embedding_model_path=path.expanduser(),
        embedding_model_local_only=True,
    )
    return SentenceTransformerEmbedder(config)


async def evaluate(
    url: str,
    *,
    strategy: str = "all",
    representation: Representation = "chunked",
    encoder: Encoder | None = None,
) -> dict:
    """Replay frozen M19B labels; writes and removes only prefixed rows in an empty *_test DB."""
    manifest = validate_manifest()
    require_evaluation_database(url)
    if strategy not in {"lexical", "semantic", "hybrid", "all"}:
        raise ValueError(f"Unknown evaluation strategy: {strategy}")
    engine = create_async_engine(url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository = MeetingHistoryRepository(sessions)
    may_have_written = False
    try:
        async with sessions() as session:
            existing = await session.scalar(select(func.count()).select_from(Meeting))
        if existing:
            raise ValueError("M19B requires an otherwise empty, dedicated *_test DB.")
        may_have_written = True
        identities = await _load_corpus(repository, MEETINGS)
        reverse = {identity: key for key, identity in identities.items()}
        want_lexical = strategy in {"lexical", "hybrid", "all"}
        want_semantic = strategy in {"semantic", "hybrid", "all"}
        chunks: list[MeetingChunk] = []
        vectors: list[list[float]] = []
        index_ms = 0.0
        active_encoder = (encoder or _model()) if want_semantic else None
        if want_semantic:
            for key, identity in identities.items():
                detail = await repository.get_meeting(identity)
                assert detail is not None
                chunks.extend(build_chunks(key, detail, representation))
            started = perf_counter()
            assert active_encoder is not None
            vectors = embed_passages(active_encoder, chunks)
            index_ms = (perf_counter() - started) * 1000
        rows: dict[str, list[dict]] = {
            name: [] for name in ("lexical", "semantic", "hybrid") if strategy in {name, "all"}
        }
        for query in QUERIES:
            lexical: list[str] = []
            lexical_ms = 0.0
            if want_lexical:
                started = perf_counter()
                lexical = [
                    reverse[item.id]
                    for item in await repository.search_meetings(query.text, TOP_K, 0)
                ]
                lexical_ms = (perf_counter() - started) * 1000
            semantic_hits: list[SemanticHit] = []
            embedding_ms = ranking_ms = 0.0
            if want_semantic:
                assert active_encoder is not None
                started = perf_counter()
                query_vector = embed_query(active_encoder, query.text)
                embedding_ms = (perf_counter() - started) * 1000
                started = perf_counter()
                semantic_hits = rank_semantic(query_vector, chunks, vectors)
                ranking_ms = (perf_counter() - started) * 1000
            semantic = [hit.meeting_key for hit in semantic_hits]
            chunk_kinds = [hit.chunk_kind for hit in semantic_hits]
            if "lexical" in rows:
                rows["lexical"].append(
                    _row(
                        query,
                        "lexical",
                        lexical,
                        {"db_ms": lexical_ms, "total_ms": lexical_ms},
                        lexical,
                        semantic,
                        chunk_kinds,
                        [{"meeting_key": key, "rank": rank} for rank, key in enumerate(lexical, 1)],
                    )
                )
            if "semantic" in rows:
                rows["semantic"].append(
                    _row(
                        query,
                        "semantic",
                        semantic,
                        {
                            "embedding_ms": embedding_ms,
                            "ranking_ms": ranking_ms,
                            "total_ms": embedding_ms + ranking_ms,
                        },
                        lexical,
                        semantic,
                        chunk_kinds,
                        [
                            {
                                "meeting_key": hit.meeting_key,
                                "rank": rank,
                                "cosine": round(hit.score, 6),
                                "best_chunk_id": hit.chunk_id,
                                "best_chunk_kind": hit.chunk_kind,
                            }
                            for rank, hit in enumerate(semantic_hits, 1)
                        ],
                    )
                )
            if "hybrid" in rows:
                started = perf_counter()
                fused = rrf(lexical, semantic)
                fusion_ms = (perf_counter() - started) * 1000
                found = [hit["meeting_key"] for hit in fused]
                rows["hybrid"].append(
                    _row(
                        query,
                        "hybrid",
                        found,
                        {
                            "lexical_ms": lexical_ms,
                            "embedding_ms": embedding_ms,
                            "ranking_ms": ranking_ms,
                            "fusion_ms": fusion_ms,
                            "total_ms": lexical_ms + embedding_ms + ranking_ms + fusion_ms,
                        },
                        lexical,
                        semantic,
                        chunk_kinds,
                        [{"rank": rank, **hit} for rank, hit in enumerate(fused, 1)],
                    )
                )
        return {
            "dataset_version": manifest["version"],
            "dataset_sha256": manifest["dataset_sha256"],
            "dataset_source_sha256": manifest["source_sha256"],
            "corpus_count": len(MEETINGS),
            "query_count": len(QUERIES),
            "model": E5_PROFILE.model_id if want_semantic else None,
            "vector_space_id": E5_PROFILE.space_id if want_semantic else None,
            "representation": {
                "name": representation if want_semantic else None,
                "artifact_only_char_limit": ARTIFACT_ONLY_CHARS,
                "artifact_line_char_window": ARTIFACT_CHARS,
                "transcript_utterance_char_window": TRANSCRIPT_CHARS,
                "max_transcript_utterances": MAX_TRANSCRIPT_UTTERANCES,
                "corpus_vector_count": len(chunks),
                "average_chunks_per_meeting": len(chunks) / len(MEETINGS),
                "index_embedding_ms": round(index_ms, 3),
            },
            "hybrid": {
                "method": "unweighted reciprocal rank fusion",
                "k": RRF_K,
                "no_answer_policy": "no threshold; semantic always returns a ranking",
            },
            "db_mutations": (
                "Inserted 32 prefixed meeting rows, utterances, artifacts; cleaned via cascade "
                "in finally. No schema or KB vector changes."
            ),
            "strategies": {name: summarize(value) for name, value in rows.items()},
        }
    finally:
        try:
            if may_have_written:
                await _clear_eval_rows(sessions)
        finally:
            await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy", choices=("lexical", "semantic", "hybrid", "all"), default="all"
    )
    parser.add_argument("--representation", choices=("artifact", "chunked"), default="chunked")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = require_evaluation_database(os.getenv("KB_TEST_DATABASE_URL"))
    report = asyncio.run(evaluate(url, strategy=args.strategy, representation=args.representation))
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
