"""Read-only M15A comparison of retrieval-query windows; never changes live meetings."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, model_validator

from meeting_copilot_backend.context_retrieval import ContextRetrievalConfig
from meeting_copilot_backend.transcript_quality import is_standalone_acknowledgement

BACKEND_ROOT = Path(__file__).resolve().parents[2]
ORION_SOURCE_DIR = BACKEND_ROOT.parent / "docs/orion_retrieval_kb_12_files"
ORION_FILENAMES = frozenset(path.name for path in ORION_SOURCE_DIR.glob("orion_*.txt"))
DEFAULT_MANIFEST = BACKEND_ROOT / "data/retrieval_query_eval/manifest.jsonl"
DEFAULT_OUTPUT = BACKEND_ROOT / "data/retrieval_query_eval/results/report.json"
PRODUCTION_QUERY_CONFIG = ContextRetrievalConfig()


class Strategy(StrEnum):
    CURRENT_ONLY = "current_only"
    CURRENT_PLUS_PREVIOUS = "current_plus_previous"
    CURRENT_ROLLING = "current_rolling"
    REFERENTIAL_PREVIOUS = "referential_previous"
    REFERENTIAL_PREVIOUS_V2 = "referential_previous_v2"


class Category(StrEnum):
    SELF_CONTAINED = "self_contained"
    COREFERENCE_REQUIRED = "coreference_required"
    SAME_TOPIC_FOLLOWUP = "same_topic_followup"
    TOPIC_SWITCH = "topic_switch"
    STALE_CONTEXT_NO_ANSWER = "stale_context_no_answer"
    AMBIGUOUS_WITHOUT_CONTEXT = "ambiguous_without_context"
    LONGER_HISTORY_RECENT_TOPIC = "longer_history_with_recent_topic"


# Deliberately small, literal cues. These do not infer a referent or answer a question.
REFERENTIAL_SIGNALS: dict[str, tuple[str, ...]] = {
    "en": (
        "it",
        "this",
        "that",
        "these",
        "those",
        "they",
        "them",
        "there",
        "same",
        "again",
        "longer",
        "shorter",
        "what about",
        "how about",
    ),
    "ru": (
        "это",
        "этот",
        "эта",
        "эти",
        "он",
        "она",
        "они",
        "его",
        "её",
        "ее",
        "их",
        "там",
        "так же",
        "снова",
        "дольше",
        "короче",
        "а что насчёт",
        "а что насчет",
        "а как насчёт",
        "а как насчет",
    ),
}


class QueryCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    language: Literal["en", "ru"]
    category: Category
    history: tuple[str, ...]
    current: str
    expected_documents: tuple[str, ...]
    expect_no_context: bool
    stale_documents: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_case(self) -> QueryCase:
        if not self.id.strip() or not self.current.strip():
            raise ValueError("id and current must be nonempty")
        if any(not utterance.strip() for utterance in self.history):
            raise ValueError("history utterances must be nonempty")
        if self.expect_no_context == bool(self.expected_documents):
            raise ValueError("expect_no_context must agree with expected_documents")
        labels = (*self.expected_documents, *self.stale_documents)
        if not ORION_FILENAMES or any(label not in ORION_FILENAMES for label in labels):
            raise ValueError("document labels must name checked-in ORION source files")
        if len(set(self.expected_documents)) != len(self.expected_documents) or len(
            set(self.stale_documents)
        ) != len(self.stale_documents):
            raise ValueError("document labels must not repeat")
        if set(self.expected_documents) & set(self.stale_documents):
            raise ValueError("expected and stale documents must be disjoint")
        if self.category in {Category.STALE_CONTEXT_NO_ANSWER, Category.AMBIGUOUS_WITHOUT_CONTEXT}:
            if not self.expect_no_context:
                raise ValueError("this category requires expect_no_context=true")
        elif self.expect_no_context:
            raise ValueError("this category requires at least one expected document")
        if (
            self.category
            in {
                Category.COREFERENCE_REQUIRED,
                Category.SAME_TOPIC_FOLLOWUP,
                Category.TOPIC_SWITCH,
            }
            and not self.history
        ):
            raise ValueError("this category requires previous conversation history")
        if self.category == Category.LONGER_HISTORY_RECENT_TOPIC and len(self.history) < 3:
            raise ValueError("longer-history cases require at least three prior utterances")
        if (
            self.category
            in {
                Category.TOPIC_SWITCH,
                Category.STALE_CONTEXT_NO_ANSWER,
                Category.LONGER_HISTORY_RECENT_TOPIC,
            }
            and not self.stale_documents
        ):
            raise ValueError("stale-topic cases require stale_documents")
        return self


def load_manifest(path: Path) -> list[QueryCase]:
    cases: list[QueryCase] = []
    ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = QueryCase.model_validate_json(line)
            if case.id in ids:
                raise ValueError(f"duplicate case id {case.id}")
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        cases.append(case)
        ids.add(case.id)
    if not cases:
        raise ValueError("retrieval query evaluation manifest must not be empty")
    if path.name == "heldout_manifest.jsonl":
        verify_heldout_freeze(path, cases)
    return cases


def verify_heldout_freeze(path: Path, cases: list[QueryCase]) -> None:
    """Fail before retrieval if the frozen held-out bytes or counts have changed."""
    metadata_path = path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        metadata.get("schema_version") != 1
        or metadata.get("sha256") != digest
        or metadata.get("case_count") != len(cases)
        or metadata.get("language_counts") != dict(Counter(case.language for case in cases))
        or metadata.get("category_counts") != dict(Counter(case.category.value for case in cases))
    ):
        raise ValueError(
            f"Held-out manifest freeze mismatch: {path}. Create a new dataset version; "
            "do not edit the frozen baseline."
        )


def has_referential_signal(text: str, language: Literal["en", "ru"]) -> bool:
    normalized = text.casefold()
    return any(
        re.search(rf"(?<!\w){re.escape(signal)}(?!\w)", normalized)
        for signal in REFERENTIAL_SIGNALS[language]
    )


def is_elliptical_followup(text: str, language: Literal["en", "ru"]) -> bool:
    """Recognize short coordinated questions, never a bare connector alone."""
    words = re.findall(r"\w+", text.casefold())
    if not words:
        return False
    first_after_connector = words[1] if len(words) > 1 else None
    if language == "en":
        if words[0] != "and":
            return False
        quantifier = tuple(words[1:3]) in {
            ("how", "many"),
            ("how", "much"),
            ("how", "long"),
        }
        fragment = first_after_connector in {"when", "where"}
    else:
        if words[0] not in {"и", "а"}:
            return False
        quantifier = first_after_connector == "сколько" or words[1:3] == ["как", "долго"]
        fragment = first_after_connector in {"когда", "где", "второй", "вторая"}
    if not ((quantifier and len(words) <= 6) or (fragment and len(words) <= 3)):
        return False
    # A named subject often makes a short question self-contained. This is a
    # generic orthographic signal, not a list of project terms or documents.
    original_words = re.findall(r"\w+", text)
    return not any(any(character.isupper() for character in word) for word in original_words[2:])


def query_context_reason_v2(case: QueryCase) -> str:
    if not case.history:
        return "current_only"
    if has_referential_signal(case.current, case.language):
        return "direct_reference"
    if is_elliptical_followup(case.current, case.language):
        return "elliptical_followup"
    return "current_only"


def build_query(case: QueryCase, strategy: Strategy) -> str:
    if strategy == Strategy.CURRENT_ONLY:
        return case.current.strip()
    if strategy == Strategy.CURRENT_PLUS_PREVIOUS:
        utterances = (*case.history[-1:], case.current)
    elif strategy == Strategy.CURRENT_ROLLING:
        # Mirror MeetingContextRetriever's deque(maxlen=3) and stripped space join.
        utterances = tuple(
            deque((*case.history, case.current), maxlen=PRODUCTION_QUERY_CONFIG.window_size)
        )
    elif strategy == Strategy.REFERENTIAL_PREVIOUS:
        utterances = (
            (*case.history[-1:], case.current)
            if has_referential_signal(case.current, case.language)
            else (case.current,)
        )
    elif strategy == Strategy.REFERENTIAL_PREVIOUS_V2:
        utterances = (
            (*case.history[-1:], case.current)
            if query_context_reason_v2(case) != "current_only"
            else (case.current,)
        )
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")
    return " ".join(utterance.strip() for utterance in utterances).strip()


def query_worth_searching(query: str) -> bool:
    return len(query.split()) >= PRODUCTION_QUERY_CONFIG.minimum_words and not (
        is_standalone_acknowledgement(query)
    )


class Candidate(Protocol):
    filename: str
    text: str
    similarity: float


Search = Callable[[str, int], Awaitable[list[Candidate]]]
Score = Callable[[list[tuple[str, str]]], Awaitable[Sequence[float]]]


def _classification(
    case: QueryCase,
    candidate_rows: list[dict[str, object]],
    final_documents: list[str],
    *,
    query_searched: bool,
) -> str:
    if case.stale_documents and set(final_documents) & set(case.stale_documents):
        return "stale_topic_bleed"
    if case.expect_no_context:
        return "pass" if not final_documents else "ambiguous_false_positive"
    if set(final_documents) & set(case.expected_documents):
        return "pass"
    if not query_searched:
        return "insufficient_context"
    expected_candidates = [
        row for row in candidate_rows if row["filename"] in case.expected_documents
    ]
    if not expected_candidates:
        return "retrieval_miss"
    if all(not row["accepted"] for row in expected_candidates):
        return "relevance_false_negative"
    if final_documents:
        return "wrong_recent_context"
    return "insufficient_context"  # Accepted E5 candidate fell beyond max_context.


def query_context_policy_expected(case: QueryCase) -> str:
    if case.category in {
        Category.COREFERENCE_REQUIRED,
        Category.SAME_TOPIC_FOLLOWUP,
        Category.LONGER_HISTORY_RECENT_TOPIC,
    }:
        return "previous_and_current"
    return "current_only"


def query_context_policy_success(case: QueryCase, query: str) -> bool:
    expected_query = case.current.strip()
    if query_context_policy_expected(case) == "previous_and_current":
        expected_query = f"{case.history[-1].strip()} {expected_query}"
    return query == expected_query


async def evaluate_case(
    case: QueryCase,
    strategy: Strategy,
    search: Search,
    score: Score,
    *,
    candidate_k: int = 5,
    threshold: float = -1.8,
    max_context: int = 3,
) -> dict[str, object]:
    query = build_query(case, strategy)
    searched = query_worth_searching(query)
    started = perf_counter()
    e5_ms = 0.0
    bge_ms = 0.0
    candidates: list[Candidate] = []
    scores: Sequence[float] = []
    if searched:
        stage_started = perf_counter()
        candidates = await search(query, candidate_k)
        e5_ms = (perf_counter() - stage_started) * 1000
        if len(candidates) > candidate_k:
            raise ValueError("retriever returned more than candidate_k candidates")
        if candidates:
            stage_started = perf_counter()
            scores = await score([(query, candidate.text) for candidate in candidates])
            bge_ms = (perf_counter() - stage_started) * 1000
            if len(scores) != len(candidates) or any(not math.isfinite(value) for value in scores):
                raise ValueError("BGE scorer returned invalid candidate scores")
    accepted_indices = [index for index, value in enumerate(scores) if value >= threshold][
        :max_context
    ]
    final_documents = [candidates[index].filename for index in accepted_indices]
    rows = [
        {
            "candidate_index": index + 1,
            "document_id": str(getattr(candidate, "document_id", "")) or None,
            "filename": candidate.filename,
            "similarity": candidate.similarity,
            "relevance_score": scores[index],
            "threshold": threshold,
            "accepted": scores[index] >= threshold,
            "selected_in_context": index in accepted_indices,
        }
        for index, candidate in enumerate(candidates)
    ]
    failure = _classification(case, rows, final_documents, query_searched=searched)
    needs_previous = case.category in {
        Category.COREFERENCE_REQUIRED,
        Category.SAME_TOPIC_FOLLOWUP,
        Category.LONGER_HISTORY_RECENT_TOPIC,
    }
    query_context_diagnostic = (
        "insufficient_context"
        if failure != "pass" and needs_previous and case.history and query == case.current.strip()
        else None
    )
    return {
        "id": case.id,
        "category": case.category.value,
        "language": case.language,
        "history": list(case.history),
        "current": case.current,
        "strategy": strategy.value,
        "query": query,
        "query_status": "searched" if searched else "skipped_query_worthiness",
        "query_context_reason": (
            query_context_reason_v2(case) if strategy == Strategy.REFERENTIAL_PREVIOUS_V2 else None
        ),
        "query_context_policy_expected": query_context_policy_expected(case),
        "query_context_policy_success": query_context_policy_success(case, query),
        "e5_candidates": rows,
        "final_context_documents": final_documents,
        "expected_documents": list(case.expected_documents),
        "expect_no_context": case.expect_no_context,
        "stale_documents": list(case.stale_documents),
        "passed": failure == "pass",
        "failure_classification": failure,
        "query_context_diagnostic": query_context_diagnostic,
        "e5_latency_ms": e5_ms,
        "bge_latency_ms": bge_ms,
        "total_retrieval_latency_ms": (perf_counter() - started) * 1000,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _latency(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"average_ms": None, "p95_ms": None}
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return {"average_ms": mean(ordered), "p95_ms": p95}


def aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    positives = [row for row in rows if not row["expect_no_context"]]
    negatives = [row for row in rows if row["expect_no_context"]]
    stale_labeled = [row for row in rows if row["stale_documents"]]

    def hit(row: dict[str, object]) -> bool:
        return bool(set(row["final_context_documents"]) & set(row["expected_documents"]))

    def category_rate(category: Category) -> float | None:
        subset = [row for row in rows if row["category"] == category.value]
        return _rate(sum(bool(row["passed"]) for row in subset), len(subset))

    return {
        "case_count": len(rows),
        "pass_rate": _rate(sum(bool(row["passed"]) for row in rows), len(rows)),
        "query_context_policy_success_rate": _rate(
            sum(bool(row["query_context_policy_success"]) for row in rows), len(rows)
        ),
        "expected_context_hit_rate": _rate(sum(hit(row) for row in positives), len(positives)),
        "expected_top_1_rate": _rate(
            sum(
                bool(row["final_context_documents"])
                and row["final_context_documents"][0] in row["expected_documents"]
                for row in positives
            ),
            len(positives),
        ),
        "expected_e5_top_1_rate": _rate(
            sum(
                bool(row["e5_candidates"])
                and row["e5_candidates"][0]["filename"] in row["expected_documents"]
                for row in positives
            ),
            len(positives),
        ),
        "no_context_precision": _rate(
            sum(not row["final_context_documents"] for row in negatives), len(negatives)
        ),
        "false_positive_context_rate": _rate(
            sum(bool(row["final_context_documents"]) for row in negatives), len(negatives)
        ),
        "topic_bleed_rate": _rate(
            sum(
                bool(set(row["final_context_documents"]) & set(row["stale_documents"]))
                for row in stale_labeled
            ),
            len(stale_labeled),
        ),
        "coreference_success_rate": category_rate(Category.COREFERENCE_REQUIRED),
        "self_contained_success_rate": category_rate(Category.SELF_CONTAINED),
        "topic_switch_success_rate": category_rate(Category.TOPIC_SWITCH),
        "stale_context_no_answer_success_rate": category_rate(Category.STALE_CONTEXT_NO_ANSWER),
        "latency": {
            key: _latency([float(row[key]) for row in rows])
            for key in ("e5_latency_ms", "bge_latency_ms", "total_retrieval_latency_ms")
        },
        "failure_counts": dict(Counter(str(row["failure_classification"]) for row in rows)),
    }


def build_report(
    cases: list[QueryCase],
    strategies: list[Strategy],
    rows: list[dict[str, object]],
    manifest: Path,
    *,
    configuration: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "configuration": configuration or {},
        "case_count": len(cases),
        "category_counts": dict(Counter(case.category.value for case in cases)),
        "strategies": [strategy.value for strategy in strategies],
        "metrics": {
            strategy.value: {
                "overall": aggregate([row for row in rows if row["strategy"] == strategy.value]),
                "per_category": {
                    category.value: aggregate(
                        [
                            row
                            for row in rows
                            if row["strategy"] == strategy.value
                            and row["category"] == category.value
                        ]
                    )
                    for category in Category
                },
            }
            for strategy in strategies
        },
        "cases": rows,
        "decision": "measurement_only_no_automatic_production_selection",
    }


async def verify_orion_documents(session: object, cases: list[QueryCase]) -> None:
    """Require indexed ready ORION files; unrelated development KB files are allowed."""
    from sqlalchemy import func, select

    from meeting_copilot_backend.knowledge_models import Document, DocumentChunk

    required = {
        label for case in cases for label in (*case.expected_documents, *case.stale_documents)
    }
    statement = (
        select(Document.filename, func.count(DocumentChunk.id))
        .outerjoin(DocumentChunk)
        .where(Document.status == "ready", Document.filename.in_(required))
        .group_by(Document.id)
    )
    rows = (await session.execute(statement)).all()
    found = [filename for filename, chunk_count in rows if chunk_count > 0]
    missing = required - set(found)
    duplicates = [filename for filename, count in Counter(found).items() if count != 1]
    if missing or duplicates:
        raise ValueError(
            "Normal dev KB requires one indexed ready copy of each ORION document. "
            f"Missing={sorted(missing)}; duplicate={sorted(duplicates)}. No data was modified."
        )


async def run_real_benchmark(
    cases: list[QueryCase], strategies: list[Strategy], manifest: Path
) -> dict[str, object]:
    """Use production E5/BGE adapters inside an enforced read-only dev-DB transaction."""
    from sqlalchemy import text
    from sqlalchemy.engine import make_url
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    from meeting_copilot_backend.embedding_profiles import E5_PROFILE
    from meeting_copilot_backend.embeddings import EmbeddingService, SentenceTransformerEmbedder
    from meeting_copilot_backend.knowledge_config import KnowledgeConfig
    from meeting_copilot_backend.relevance import MODEL_ID, RelevanceConfig, RelevanceService
    from meeting_copilot_backend.retrieval import RetrievalService

    knowledge = KnowledgeConfig()
    relevance_config = RelevanceConfig.from_environment()
    if knowledge.embedding_model != E5_PROFILE.model_id:
        raise ValueError(f"M15A requires production embeddings: {E5_PROFILE.model_id}")
    if (
        not relevance_config.enabled
        or relevance_config.model_id != MODEL_ID
        or relevance_config.threshold != -1.8
        or relevance_config.candidate_k != 5
        or relevance_config.max_context != 3
    ):
        raise ValueError(
            "M15A requires enabled production BGE settings: threshold=-1.8, K=5, max=3"
        )
    url = make_url(knowledge.database_url)
    if (
        url.drivername != "postgresql+asyncpg"
        or url.host not in {"127.0.0.1", "localhost", "::1"}
        or url.database != "meeting_copilot"
    ):
        raise ValueError("M15A requires the local PostgreSQL meeting_copilot development DB")

    engine = create_async_engine(knowledge.database_url)
    try:
        async with engine.connect() as connection:
            async with connection.begin():
                await connection.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                )
                async with AsyncSession(bind=connection, expire_on_commit=False) as session:
                    await verify_orion_documents(session, cases)
                    embeddings = EmbeddingService(SentenceTransformerEmbedder(knowledge))
                    retrieval = RetrievalService(embeddings)
                    relevance = RelevanceService(relevance_config)
                    # Exclude one-time model loading from per-query latency.
                    await embeddings.warmup()
                    await asyncio.to_thread(
                        relevance._score_batch, [("warmup query", "warmup document")]
                    )

                    async def search(query: str, limit: int) -> list[Candidate]:
                        return await retrieval.search(query, limit, session)

                    async def score(pairs: list[tuple[str, str]]) -> Sequence[float]:
                        # Same locked scorer/validation used by RelevanceService.filter.
                        return await asyncio.to_thread(relevance._score_batch, pairs)

                    rows = [
                        await evaluate_case(
                            case,
                            strategy,
                            search,
                            score,
                            candidate_k=relevance_config.candidate_k,
                            threshold=relevance_config.threshold,
                            max_context=relevance_config.max_context,
                        )
                        for case in cases
                        for strategy in strategies
                    ]
    finally:
        await engine.dispose()
    return build_report(
        cases,
        strategies,
        rows,
        manifest,
        configuration={
            "embedding_model": knowledge.embedding_model,
            "bge_model": relevance_config.model_id,
            "threshold": relevance_config.threshold,
            "candidate_k": relevance_config.candidate_k,
            "max_context": relevance_config.max_context,
            "database_mode": "read_only_repeatable_read",
            "semantic_repair": "disabled",
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--strategy", choices=[item.value for item in Strategy], action="append")
    selection.add_argument("--all-strategies", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cases = load_manifest(args.manifest)
    strategies = [Strategy(value) for value in args.strategy] if args.strategy else list(Strategy)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "case_count": len(cases),
                    "strategies": [strategy.value for strategy in strategies],
                    "queries": [
                        {
                            "id": case.id,
                            "strategy": strategy.value,
                            "query": build_query(case, strategy),
                            "query_worth_searching": query_worth_searching(
                                build_query(case, strategy)
                            ),
                        }
                        for case in cases
                        for strategy in strategies
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.output.exists():
        raise FileExistsError(f"Report already exists: {args.output}")
    report = asyncio.run(run_real_benchmark(cases, strategies, args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved retrieval-query evaluation report: {args.output}")


if __name__ == "__main__":
    main()
