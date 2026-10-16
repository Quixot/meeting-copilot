"""Conservative production retrieval-query selection from accepted utterances."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class RetrievalQueryStrategy(StrEnum):
    REFERENTIAL_PREVIOUS = "referential_previous"
    CURRENT_ROLLING = "current_rolling"


# Frozen M15 v1 literal cues. V2's elliptical-follow-up rule is evaluation-only.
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


@dataclass(frozen=True)
class RetrievalQueryDecision:
    query: str
    included_previous: bool
    reason: str
    utterance_count: int


def has_referential_signal(text: str, language: str) -> bool:
    normalized = text.casefold()
    return any(
        re.search(rf"(?<!\w){re.escape(signal)}(?!\w)", normalized)
        for signal in REFERENTIAL_SIGNALS.get(language, ())
    )


def build_retrieval_query(
    history: Sequence[str],
    current: str,
    language: str,
    strategy: RetrievalQueryStrategy,
) -> RetrievalQueryDecision:
    if strategy is RetrievalQueryStrategy.CURRENT_ROLLING:
        utterances = (*history, current)
        reason = "rolling_history"
    elif strategy is RetrievalQueryStrategy.REFERENTIAL_PREVIOUS:
        if not history:
            utterances = (current,)
            reason = "no_previous"
        elif has_referential_signal(current, language):
            utterances = (history[-1], current)
            reason = "direct_reference"
        else:
            utterances = (current,)
            reason = "current_only"
    else:
        raise ValueError(f"Unsupported retrieval query strategy: {strategy}")
    return RetrievalQueryDecision(
        query=" ".join(utterance.strip() for utterance in utterances).strip(),
        included_previous=len(utterances) > 1,
        reason=reason,
        utterance_count=len(utterances),
    )
