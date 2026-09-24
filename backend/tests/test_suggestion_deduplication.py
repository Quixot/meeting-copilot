import pytest

from meeting_copilot_backend.suggestion_deduplication import (
    normalize_for_recent_action_echo,
    postprocess_suggestions,
    should_suppress_recent_action_echo,
)
from meeting_copilot_backend.suggestions import (
    MeetingUtterance,
    Suggestion,
    SuggestionConfig,
    SuggestionCoordinator,
    SuggestionRequest,
    SuggestionResponse,
)

ACTION_TEXT = "Alex will update project.md before tomorrow's review."


def request(
    *,
    utterance: str = ACTION_TEXT,
    recent: list[Suggestion] | None = None,
) -> SuggestionRequest:
    return SuggestionRequest(
        utterances=[MeetingUtterance(source="microphone", text=utterance)],
        context_results=[],
        recent_suggestions=(
            [Suggestion(kind="action", text=ACTION_TEXT)] if recent is None else recent
        ),
    )


@pytest.mark.parametrize("kind", ["action", "suggested_response"])
def test_suppresses_ungrounded_action_echoes(kind: str) -> None:
    assert should_suppress_recent_action_echo(
        request(),
        Suggestion(kind=kind, text="Please make sure that happens."),
    )


def test_normalization_accepts_case_whitespace_and_simple_punctuation() -> None:
    assert normalize_for_recent_action_echo(
        " Alex will update project.md before tomorrow's review! "
    ) == (normalize_for_recent_action_echo("alex   will update project md before tomorrows review"))
    assert should_suppress_recent_action_echo(
        request(utterance=" ALEX will update project md before tomorrows review! "),
        Suggestion(kind="action", text="Track the update."),
    )


def test_unrelated_or_grounded_suggestions_are_not_suppressed() -> None:
    assert not should_suppress_recent_action_echo(
        request(utterance="Jamie will publish the release notes."),
        Suggestion(kind="action", text="Track the release notes."),
    )
    assert not should_suppress_recent_action_echo(
        request(),
        Suggestion(kind="technical_risk", text="The change risks inconsistent state."),
    )
    assert not should_suppress_recent_action_echo(
        request(),
        Suggestion(kind="contradiction", text="This conflicts with the decision."),
    )
    assert not should_suppress_recent_action_echo(
        request(),
        Suggestion(
            kind="previous_decision",
            text="Python owns business logic.",
            evidence_chunk_ids=["decision-1"],
        ),
    )
    assert not should_suppress_recent_action_echo(
        request(),
        Suggestion(
            kind="suggested_response",
            text="The documented decision is still applicable.",
            evidence_chunk_ids=["decision-1"],
        ),
    )


def test_no_recent_action_or_no_matching_current_utterance_is_not_suppressed() -> None:
    candidate = Suggestion(kind="suggested_response", text="Please make the update.")
    assert not should_suppress_recent_action_echo(request(recent=[]), candidate)
    assert not should_suppress_recent_action_echo(
        request(utterance="The review is tomorrow."),
        candidate,
    )


class SequenceGenerator:
    def __init__(self, responses: list[SuggestionResponse]) -> None:
        self._responses = responses
        self.requests: list[SuggestionRequest] = []

    async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
        self.requests.append(request)
        return self._responses.pop(0)


@pytest.mark.anyio
async def test_coordinator_passes_recent_suggestions_and_suppresses_echo() -> None:
    action = Suggestion(kind="action", text=ACTION_TEXT)
    echoed_response = Suggestion(
        kind="suggested_response",
        text="Please make sure that happens.",
    )
    generator = SequenceGenerator(
        [
            SuggestionResponse(suggestions=[action]),
            SuggestionResponse(suggestions=[echoed_response]),
        ]
    )
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(
        generator,
        emit,
        SuggestionConfig(debounce_seconds=0),
    )
    coordinator.add_utterance("microphone", ACTION_TEXT)
    coordinator.context_updated([])
    assert coordinator._task is not None
    await coordinator._task

    coordinator.context_updated([])
    assert coordinator._task is not None
    await coordinator._task

    assert generator.requests[1].recent_suggestions == [action]
    assert events[0]["suggestions"] == [action.model_dump(mode="json")]
    assert events[1]["suggestions"] == []
    assert list(coordinator._recent_suggestions) == [action]


def test_postprocess_preserves_order_filters_only_echoes_and_does_not_mutate() -> None:
    echoed = Suggestion(kind="action", text="Repeat the action.")
    retained = Suggestion(kind="technical_risk", text="This risks inconsistent state.")
    grounded_reply = Suggestion(
        kind="suggested_response",
        text="The documented decision remains applicable.",
        evidence_chunk_ids=["decision-1"],
    )
    raw = [echoed, retained, grounded_reply]

    final = postprocess_suggestions(request(), raw)

    assert final == [retained, grounded_reply]
    assert raw == [echoed, retained, grounded_reply]


def test_postprocess_handles_empty_and_all_suppressed_inputs() -> None:
    assert postprocess_suggestions(request(), []) == []
    assert (
        postprocess_suggestions(
            request(),
            [
                Suggestion(kind="action", text="Repeat the action."),
                Suggestion(kind="suggested_response", text="Please make the update."),
            ],
        )
        == []
    )
