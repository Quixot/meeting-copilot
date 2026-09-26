"""Deterministic, conservative filtering for transcripts used in reasoning."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

# Kept here so the quality gate and retrieval query-worthiness check do not
# silently diverge. These are only low-information when they make up the whole
# (or overwhelming majority) of an utterance.
ACKNOWLEDGEMENT_PHRASES = frozenset(
    {
        "okay",
        "ok",
        "yes",
        "yeah",
        "yep",
        "right",
        "thanks",
        "thank you",
        "uh",
        "um",
        "hmm",
        "mm-hmm",
        "sure",
    }
)

_FILLER_TOKENS = frozenset(
    {
        "okay",
        "ok",
        "yes",
        "yeah",
        "yep",
        "right",
        "thanks",
        "thank",
        "you",
        "uh",
        "um",
        "hmm",
        "mm",
        "sure",
        "so",
    }
)
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class TranscriptQualityReason(StrEnum):
    FILLER_ONLY = "filler_only"
    EXCESSIVE_FILLER = "excessive_filler"
    PATHOLOGICAL_REPETITION = "pathological_repetition"
    INSUFFICIENT_INFORMATION = "insufficient_information"


@dataclass(frozen=True)
class TranscriptQualityDiagnostics:
    normalized_text: str
    token_count: int
    unique_token_count: int
    filler_ratio: float
    dominant_token_ratio: float
    adjacent_repeat_count: int


@dataclass(frozen=True)
class TranscriptQualityDecision:
    accepted_for_reasoning: bool
    reasons: tuple[TranscriptQualityReason, ...]
    diagnostics: TranscriptQualityDiagnostics


class TranscriptQualityGate:
    """Reject only clearly low-information transcript text before reasoning."""

    def evaluate(self, text: str) -> TranscriptQualityDecision:
        tokens = _normalize_and_tokenize(text)
        token_count = len(tokens)
        token_counts = Counter(tokens)
        unique_token_count = len(token_counts)
        filler_count = sum(token in _FILLER_TOKENS for token in tokens)
        filler_ratio = filler_count / token_count if token_count else 0.0
        dominant_count = max(token_counts.values(), default=0)
        dominant_token_ratio = dominant_count / token_count if token_count else 0.0
        adjacent_repeat_count = sum(
            current == previous for previous, current in zip(tokens, tokens[1:], strict=False)
        )
        diagnostics = TranscriptQualityDiagnostics(
            normalized_text=" ".join(tokens),
            token_count=token_count,
            unique_token_count=unique_token_count,
            filler_ratio=filler_ratio,
            dominant_token_ratio=dominant_token_ratio,
            adjacent_repeat_count=adjacent_repeat_count,
        )
        reasons = self._rejection_reasons(diagnostics)
        return TranscriptQualityDecision(
            accepted_for_reasoning=not reasons,
            reasons=reasons,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _rejection_reasons(
        diagnostics: TranscriptQualityDiagnostics,
    ) -> tuple[TranscriptQualityReason, ...]:
        if diagnostics.token_count == 0:
            return (TranscriptQualityReason.INSUFFICIENT_INFORMATION,)

        reasons: list[TranscriptQualityReason] = []
        if diagnostics.filler_ratio == 1.0:
            reasons.append(TranscriptQualityReason.FILLER_ONLY)
        elif diagnostics.token_count >= 5 and diagnostics.filler_ratio >= 0.8:
            reasons.append(TranscriptQualityReason.EXCESSIVE_FILLER)

        if (
            diagnostics.token_count >= 8
            and diagnostics.filler_ratio >= 0.75
            and diagnostics.dominant_token_ratio >= 0.4
            and diagnostics.adjacent_repeat_count >= 2
        ):
            reasons.append(TranscriptQualityReason.PATHOLOGICAL_REPETITION)
        return tuple(reasons)


def _normalize_and_tokenize(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("-", " ")
    return tuple(_TOKEN_PATTERN.findall(normalized))


_NORMALIZED_ACKNOWLEDGEMENTS = frozenset(
    " ".join(_normalize_and_tokenize(phrase)) for phrase in ACKNOWLEDGEMENT_PHRASES
)


def is_standalone_acknowledgement(text: str) -> bool:
    """Return whether text contains only one configured acknowledgement phrase."""
    return " ".join(_normalize_and_tokenize(text)) in _NORMALIZED_ACKNOWLEDGEMENTS
