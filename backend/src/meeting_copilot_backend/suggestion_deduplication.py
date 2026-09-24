"""Conservative, explainable suppression of echoed recent actions."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from meeting_copilot_backend.suggestions import Suggestion, SuggestionRequest


class UtteranceLike(Protocol):
    text: str


class SuggestionLike(Protocol):
    kind: str
    text: str
    evidence_chunk_ids: list[str]


class SuggestionRequestLike(Protocol):
    utterances: list[UtteranceLike]
    recent_suggestions: list[SuggestionLike]


def normalize_for_recent_action_echo(text: str) -> str:
    """Normalize only superficial text differences for exact action matching."""
    without_punctuation = "".join(
        (
            ""
            if character in {chr(39), chr(0x2019)}
            else " "
            if unicodedata.category(character).startswith("P")
            else character
        )
        for character in text.casefold()
    )
    return " ".join(without_punctuation.split())


def should_suppress_recent_action_echo(
    request: SuggestionRequestLike,
    suggestion: SuggestionLike,
) -> bool:
    """Suppress an ungrounded action/reply that echoes an active recent action.

    This deliberately does not attempt semantic similarity. It only acts when a
    current utterance exactly matches a recent action after superficial text
    normalization, and the candidate provides no grounded evidence.
    """
    if suggestion.kind not in {"action", "suggested_response"}:
        return False
    if suggestion.evidence_chunk_ids:
        return False

    current_utterances = {
        normalize_for_recent_action_echo(utterance.text) for utterance in request.utterances
    }
    recent_actions = {
        normalize_for_recent_action_echo(recent.text)
        for recent in request.recent_suggestions
        if recent.kind == "action"
    }
    return bool(current_utterances & recent_actions)


def postprocess_suggestions(
    request: SuggestionRequest,
    suggestions: Sequence[Suggestion],
) -> list[Suggestion]:
    """Return the final suggestions production may surface without mutating inputs."""
    return [
        suggestion
        for suggestion in suggestions
        if not should_suppress_recent_action_echo(request, suggestion)
    ]
