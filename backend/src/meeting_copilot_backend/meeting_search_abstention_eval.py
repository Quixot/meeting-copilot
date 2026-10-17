"""Development calibration and blind validation for meeting-search abstention."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import MeetingDetail, MeetingTranscriptEntry
from meeting_copilot_backend.meeting_search_abstention import (
    AbstentionPolicy,
    grouped_gate_metrics,
    semantic_relevance_decision,
)
from meeting_copilot_backend.meeting_search_abstention_dev import HARD_NEGATIVES
from meeting_copilot_backend.meeting_search_eval_data import MEETINGS as DEV_MEETINGS
from meeting_copilot_backend.meeting_search_eval_data import QUERIES as DEV_QUERIES
from meeting_copilot_backend.meeting_search_m19b import (
    Encoder,
    SemanticHit,
    _model,
    build_chunks,
    embed_passages,
    embed_query,
    rank_semantic,
)


def _development_detail(meeting) -> MeetingDetail:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MeetingDetail(
        id=uuid4(),
        started_at=now,
        ended_at=now,
        title=meeting.key,
        artifact_status="ready",
        transcript=[
            MeetingTranscriptEntry(sequence=index, source="microphone", text=text)
            for index, text in enumerate(meeting.transcript)
        ],
        artifact=MeetingArtifact(
            summary=meeting.summary,
            decisions=[ArtifactTextItem(text=text) for text in meeting.decisions],
            action_items=[
                ArtifactActionItem(text=text, owner=owner, due=due)
                for text, owner, due in meeting.actions
            ],
            unresolved_questions=[ArtifactTextItem(text=text) for text in meeting.questions],
        ),
    )


def development_rankings(encoder: Encoder | None = None) -> list[dict]:
    """Use M19A development meetings plus labeled hard negatives, never M19B."""
    encoder = encoder or _model()
    chunks = [
        chunk
        for meeting in DEV_MEETINGS
        for chunk in build_chunks(meeting.key, _development_detail(meeting), "chunked")
    ]
    vectors = embed_passages(encoder, chunks)
    return [
        {
            "id": query.key,
            "query": query.text,
            "language": query.language,
            "kind": query.kind,
            "relevant": list(query.relevant),
            "hits": [
                asdict(hit)
                for hit in rank_semantic(embed_query(encoder, query.text), chunks, vectors)
            ],
        }
        for query in (*DEV_QUERIES, *HARD_NEGATIVES)
    ]


def _hits(row: dict) -> list[SemanticHit]:
    return [SemanticHit(**hit) for hit in row["hits"]]


def gated_rows(rankings: list[dict], policy: AbstentionPolicy | None) -> list[dict]:
    rows = []
    for row in rankings:
        hits = _hits(row)
        decision = semantic_relevance_decision(hits, policy) if policy else None
        accepted = decision.accepted if decision else bool(hits)
        rows.append(
            {
                "id": row["id"],
                "query": row["query"],
                "language": row["language"],
                "kind": row["kind"],
                "relevant": row["relevant"],
                "found": [hit.meeting_key for hit in hits] if accepted else [],
                "accepted": accepted,
                "top1_score": hits[0].score if hits else None,
                "margin": hits[0].score - hits[1].score if len(hits) > 1 else None,
                "gate_reason": decision.reason if decision else "ungated",
                "best_chunk_id": hits[0].chunk_id if hits else None,
            }
        )
    return rows


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return {
        "count": len(ordered),
        "min": ordered[0],
        "q10": ordered[int(0.10 * (len(ordered) - 1))],
        "q25": ordered[int(0.25 * (len(ordered) - 1))],
        "median": ordered[int(0.50 * (len(ordered) - 1))],
        "q75": ordered[int(0.75 * (len(ordered) - 1))],
        "q90": ordered[int(0.90 * (len(ordered) - 1))],
        "max": ordered[-1],
    }


def development_report(rankings: list[dict]) -> dict:
    positive = [row for row in rankings if row["relevant"]]
    negative = [row for row in rankings if not row["relevant"]]
    candidates = [
        AbstentionPolicy(threshold / 100, margin)
        for threshold in range(70, 91, 2)
        for margin in (None, 0.01, 0.02, 0.04)
    ]
    bakeoff = []
    for policy in candidates:
        results = grouped_gate_metrics(gated_rows(rankings, policy))["overall"]
        bakeoff.append({"policy": asdict(policy), "metrics": results})
    return {
        "source": "M19A observed development corpus plus 16 explicitly labeled hard negatives",
        "meeting_count": len(DEV_MEETINGS),
        "query_count": len(rankings),
        "answerable_count": len(positive),
        "no_answer_count": len(negative),
        "no_answer_hard_count": len(HARD_NEGATIVES),
        "ungated": grouped_gate_metrics(gated_rows(rankings, None)),
        "score_distributions": {
            "answerable_top1": distribution([row["hits"][0]["score"] for row in positive]),
            "no_answer_top1": distribution([row["hits"][0]["score"] for row in negative]),
            "answerable_margin": distribution(
                [
                    row["hits"][0]["score"] - row["hits"][1]["score"]
                    for row in positive
                    if len(row["hits"]) > 1
                ]
            ),
            "no_answer_margin": distribution(
                [
                    row["hits"][0]["score"] - row["hits"][1]["score"]
                    for row in negative
                    if len(row["hits"]) > 1
                ]
            ),
        },
        "bakeoff": bakeoff,
        "queries": rankings,
    }


def development_main() -> None:
    report = development_report(development_rankings())
    path = Path("backend/reports/m19b1_development_calibration.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"bakeoff", "queries"}},
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Report: {path}")


if __name__ == "__main__":
    development_main()
