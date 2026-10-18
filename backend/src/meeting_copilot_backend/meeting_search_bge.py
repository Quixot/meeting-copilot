"""Production-neutral cross-encoder decisions over E5 meeting candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol, Sequence


class CrossEncoderScorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> Sequence[float]: ...


@dataclass(frozen=True)
class MeetingCandidate:
    meeting_key: str
    e5_rank: int
    chunk_id: str
    text: str


@dataclass(frozen=True)
class BgeSelection:
    selected_meeting: str | None
    selected_rank: int | None
    candidates: tuple[tuple[str, float, bool], ...]


def select_meeting(
    query: str,
    candidates: list[MeetingCandidate],
    scorer: CrossEncoderScorer,
    *,
    strategy: Literal["top1", "top3"],
    threshold: float,
) -> BgeSelection:
    """Score exactly one batch; Top3 chooses the best accepted raw logit."""
    if not math.isfinite(threshold):
        raise ValueError("BGE threshold must be finite.")
    if strategy not in {"top1", "top3"}:
        raise ValueError("Unknown BGE meeting strategy.")
    unique = list(dict.fromkeys(candidate.meeting_key for candidate in candidates))
    deduped = [next(item for item in candidates if item.meeting_key == key) for key in unique]
    selected = deduped[: 1 if strategy == "top1" else 3]
    if not selected:
        return BgeSelection(None, None, ())
    scores = [float(value) for value in scorer.score([(query, item.text) for item in selected])]
    if len(scores) != len(selected) or not all(math.isfinite(score) for score in scores):
        raise ValueError("BGE must return one finite raw logit per candidate.")
    accepted = [
        (item, score) for item, score in zip(selected, scores, strict=True) if score >= threshold
    ]
    winner = min(
        accepted,
        key=lambda pair: (-pair[1], pair[0].e5_rank, pair[0].meeting_key),
        default=None,
    )
    return BgeSelection(
        winner[0].meeting_key if winner else None,
        winner[0].e5_rank if winner else None,
        tuple(
            (item.meeting_key, score, score >= threshold)
            for item, score in zip(selected, scores, strict=True)
        ),
    )
