"""Production-neutral, deterministic gate for ranked semantic meeting candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, TypeVar


class ScoredMeeting(Protocol):
    @property
    def score(self) -> float: ...


HitT = TypeVar("HitT", bound=ScoredMeeting)


@dataclass(frozen=True)
class AbstentionPolicy:
    top1_threshold: float
    minimum_margin: float | None = None

    def __post_init__(self) -> None:
        if not -1 <= self.top1_threshold <= 1:
            raise ValueError("Cosine threshold must be in [-1, 1].")
        if self.minimum_margin is not None and not 0 <= self.minimum_margin <= 2:
            raise ValueError("Minimum margin must be in [0, 2].")


@dataclass(frozen=True)
class AbstentionDecision:
    accepted: bool
    top1_score: float | None
    top2_score: float | None
    margin: float | None
    reason: str


def semantic_relevance_decision(
    hits: Sequence[ScoredMeeting], policy: AbstentionPolicy
) -> AbstentionDecision:
    """Gate the top meeting's best chunk; retain the input meeting order if accepted.

    Policy B uses AND: score >= threshold AND margin >= minimum_margin.
    With one candidate there is no competing meeting, so the margin condition passes.
    """
    if not hits:
        return AbstentionDecision(False, None, None, None, "no_candidate")
    top1 = hits[0].score
    top2 = hits[1].score if len(hits) > 1 else None
    margin = top1 - top2 if top2 is not None else None
    if top1 < policy.top1_threshold:
        return AbstentionDecision(False, top1, top2, margin, "below_threshold")
    if policy.minimum_margin is not None and margin is not None and margin < policy.minimum_margin:
        return AbstentionDecision(False, top1, top2, margin, "below_margin")
    return AbstentionDecision(True, top1, top2, margin, "accepted")


def gated_hits(hits: list[HitT], policy: AbstentionPolicy) -> list[HitT]:
    return hits if semantic_relevance_decision(hits, policy).accepted else []


def gate_metrics(rows: list[dict]) -> dict:
    """Rows contain relevant IDs, found IDs, accepted, language, and category."""
    positives = [row for row in rows if row["relevant"]]
    negatives = [row for row in rows if not row["relevant"]]

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    def first_rank(row: dict) -> int | None:
        return next(
            (rank for rank, key in enumerate(row["found"], 1) if key in row["relevant"]),
            None,
        )

    ranks = [first_rank(row) for row in positives]
    return {
        "query_count": len(rows),
        "answerable_count": len(positives),
        "no_answer_count": len(negatives),
        "hit_at_1": rate(sum(rank == 1 for rank in ranks), len(positives)),
        "hit_at_3": rate(sum(rank is not None and rank <= 3 for rank in ranks), len(positives)),
        "mrr": rate(sum(1 / rank if rank else 0 for rank in ranks), len(positives)),
        "accepted_answer_rate": rate(sum(row["accepted"] for row in positives), len(positives)),
        "false_abstention_rate": rate(
            sum(not row["accepted"] for row in positives), len(positives)
        ),
        "no_answer_abstention_rate": rate(
            sum(not row["accepted"] for row in negatives), len(negatives)
        ),
        "no_answer_false_positive_rate": rate(
            sum(row["accepted"] for row in negatives), len(negatives)
        ),
    }


def grouped_gate_metrics(rows: list[dict]) -> dict:
    return {
        "overall": gate_metrics(rows),
        "by_language": {
            language: gate_metrics([row for row in rows if row["language"] == language])
            for language in ("en", "ru")
        },
        "by_category": {
            category: gate_metrics([row for row in rows if row["kind"] == category])
            for category in sorted({row["kind"] for row in rows})
        },
    }
