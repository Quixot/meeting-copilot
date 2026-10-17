"""Fixed PostgreSQL lexical meeting-search evaluation against an isolated test DB."""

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
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    ArtifactUtterance,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import MeetingHistoryRepository
from meeting_copilot_backend.meeting_models import Meeting
from meeting_copilot_backend.meeting_search_eval_data import MEETINGS, QUERIES, EvalQuery

SESSION_PREFIX = "m19a-eval-"


def require_evaluation_database(url: str | None) -> str:
    if not url:
        raise ValueError("Set KB_TEST_DATABASE_URL to a migrated, dedicated PostgreSQL *_test DB.")
    parsed = make_url(url)
    if parsed.drivername != "postgresql+asyncpg" or not (parsed.database or "").endswith("_test"):
        raise ValueError("Meeting search evaluation requires postgresql+asyncpg and a *_test DB.")
    return url


def fixture_hash() -> str:
    fixture = {
        "meetings": [asdict(item) for item in MEETINGS],
        "queries": [asdict(item) for item in QUERIES],
    }
    return hashlib.sha256(
        json.dumps(fixture, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def failure_category(query: EvalQuery, found: list[str]) -> str | None:
    if not query.relevant:
        return "expected-no-result failure" if found else None
    ranks = [found.index(key) + 1 for key in query.relevant if key in found]
    if ranks and min(ranks) == 1:
        return None
    if query.kind in {"paraphrase", "morphology"}:
        return query.failure_hint
    if ranks:
        if query.kind in {"decision", "unresolved"}:
            return "artifact/transcript weighting"
        if query.kind in {"natural_question", "owner_due"}:
            return "noisy common terms"
        return "ranking error"
    if found and query.kind in {"natural_question", "owner_due", "unresolved"}:
        return "noisy common terms"
    return "lexical mismatch / paraphrase"


def metrics(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["relevant"]]
    no_answer = [row for row in rows if not row["relevant"]]
    latencies = sorted(row["latency_ms"] for row in rows)
    failures: dict[str, int] = {}
    for row in rows:
        if row["failure_category"]:
            failures[row["failure_category"]] = failures.get(row["failure_category"], 0) + 1
    return {
        "query_count": len(rows),
        "answerable_count": len(answerable),
        "no_answer_count": len(no_answer),
        "hit_at_1": sum(row["first_relevant_rank"] == 1 for row in answerable) / len(answerable)
        if answerable
        else None,
        "hit_at_3": sum(
            row["first_relevant_rank"] is not None and row["first_relevant_rank"] <= 3
            for row in answerable
        )
        / len(answerable)
        if answerable
        else None,
        "mrr": sum(
            1 / row["first_relevant_rank"] if row["first_relevant_rank"] else 0
            for row in answerable
        )
        / len(answerable)
        if answerable
        else None,
        "no_result_precision": sum(not row["found"] for row in no_answer) / len(no_answer)
        if no_answer
        else None,
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_latency_ms": latencies[max(0, int(len(latencies) * 0.95 + 0.999) - 1)]
        if latencies
        else None,
        "failures": failures,
        "false_positive_count": sum(bool(row["found"]) for row in no_answer),
    }


async def _clear_eval_rows(sessions: async_sessionmaker) -> None:
    async with sessions() as session, session.begin():
        await session.execute(delete(Meeting).where(Meeting.session_id.like(f"{SESSION_PREFIX}%")))


async def evaluate(url: str) -> dict:
    require_evaluation_database(url)
    engine = create_async_engine(url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository = MeetingHistoryRepository(sessions)
    try:
        await _clear_eval_rows(sessions)
        async with sessions() as session:
            existing = await session.scalar(select(func.count()).select_from(Meeting))
        if existing:
            raise ValueError("Evaluation requires an otherwise empty, dedicated *_test DB.")

        identities: dict[str, UUID] = {}
        baseline = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)
        for index, item in enumerate(MEETINGS):
            ended_at = baseline + timedelta(hours=index)
            record = await repository.finalize(
                f"{SESSION_PREFIX}{item.key}",
                ended_at - timedelta(minutes=30),
                ended_at,
                [
                    ArtifactUtterance(
                        source="microphone" if utterance_index % 2 == 0 else "system",
                        text=value,
                    )
                    for utterance_index, value in enumerate(item.transcript)
                ],
                generate_artifact=True,
            )
            assert record.created
            await repository.store_artifact(
                record.id,
                f"{SESSION_PREFIX}{item.key}",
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

        reverse = {identity: key for key, identity in identities.items()}
        rows = []
        for query in QUERIES:
            started = perf_counter()
            results = await repository.search_meetings(query.text, 10, 0)
            elapsed_ms = (perf_counter() - started) * 1000
            found = [reverse[item.id] for item in results]
            ranks = [found.index(key) + 1 for key in query.relevant if key in found]
            rows.append(
                {
                    "id": query.key,
                    "language": query.language,
                    "kind": query.kind,
                    "query": query.text,
                    "relevant": list(query.relevant),
                    "found": found,
                    "first_relevant_rank": min(ranks) if ranks else None,
                    "latency_ms": round(elapsed_ms, 3),
                    "failure_category": failure_category(query, found),
                }
            )

        return {
            "method": "PostgreSQL simple FTS weighted A/B/C, plainto_tsquery",
            "fixture_sha256": fixture_hash(),
            "corpus_count": len(MEETINGS),
            "query_count": len(QUERIES),
            "overall": metrics(rows),
            "by_language": {
                language: metrics([row for row in rows if row["language"] == language])
                for language in ("en", "ru")
            },
            "by_query_type": {
                kind: metrics([row for row in rows if row["kind"] == kind])
                for kind in sorted({row["kind"] for row in rows})
            },
            "queries": rows,
        }
    finally:
        await _clear_eval_rows(sessions)
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("m19a", "m19b"), default="m19a")
    parser.add_argument(
        "--strategy", choices=("lexical", "semantic", "hybrid", "all"), default="lexical"
    )
    parser.add_argument("--representation", choices=("artifact", "chunked"), default="chunked")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = require_evaluation_database(os.getenv("KB_TEST_DATABASE_URL"))
    if args.dataset == "m19b":
        from meeting_copilot_backend.meeting_search_m19b import evaluate as evaluate_m19b

        report = asyncio.run(
            evaluate_m19b(url, strategy=args.strategy, representation=args.representation)
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {name: result["overall"] for name, result in report["strategies"].items()},
                indent=2,
            )
        )
        print(f"Report: {args.output}")
        return
    if args.strategy != "lexical":
        parser.error("M19A supports lexical evaluation only.")
    report = asyncio.run(evaluate(url))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Meeting search evaluation: {len(MEETINGS)} meetings, {len(QUERIES)} queries")
    print(json.dumps(report["overall"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
