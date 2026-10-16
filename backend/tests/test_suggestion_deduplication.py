import asyncio
import logging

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
    suggestion_transport_payloads,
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

    updated_events = [event for event in events if event["type"] == "suggestion.updated"]
    assert generator.requests[1].recent_suggestions == [action]
    assert updated_events[0]["suggestions"] == [action.model_dump(mode="json")]
    assert updated_events[1]["suggestions"] == []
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


@pytest.mark.anyio
async def test_coordinator_emits_started_before_matching_updated() -> None:
    generator = SequenceGenerator(
        [SuggestionResponse(suggestions=[Suggestion(kind="question", text="Clarify ownership.")])]
    )
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(generator, emit, SuggestionConfig(debounce_seconds=0))
    coordinator.add_utterance("microphone", "Please clarify the current ownership decision.")
    coordinator.context_updated([])
    assert coordinator._task is not None
    await coordinator._task

    assert [event["type"] for event in events] == ["suggestion.started", "suggestion.updated"]
    assert events[0]["generation_id"] == events[1]["generation_id"]


@pytest.mark.anyio
async def test_coordinator_emits_empty_success_with_matching_generation_id() -> None:
    generator = SequenceGenerator([SuggestionResponse()])
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(generator, emit, SuggestionConfig(debounce_seconds=0))
    coordinator.add_utterance("system", "We need to decide the next implementation step.")
    coordinator.context_updated([])
    assert coordinator._task is not None
    await coordinator._task

    assert events[-1] == {
        "type": "suggestion.updated",
        "generation_id": events[0]["generation_id"],
        "suggestions": [],
    }


@pytest.mark.anyio
async def test_coordinator_error_has_matching_generation_id() -> None:
    class FailingGenerator:
        async def generate(self, _request: SuggestionRequest) -> SuggestionResponse:
            raise RuntimeError("provider unavailable")

    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(
        FailingGenerator(), emit, SuggestionConfig(debounce_seconds=0)
    )
    coordinator.add_utterance("system", "We need to decide the next implementation step.")
    coordinator.context_updated([])
    assert coordinator._task is not None
    await coordinator._task

    assert [event["type"] for event in events] == ["suggestion.started", "suggestion.error"]
    assert events[0]["generation_id"] == events[1]["generation_id"]


@pytest.mark.anyio
async def test_sequential_generations_have_distinct_ids_and_terminal_events() -> None:
    first = Suggestion(kind="question", text="Who owns this change?")
    second = Suggestion(kind="question", text="When will it land?")
    generator = SequenceGenerator(
        [SuggestionResponse(suggestions=[first]), SuggestionResponse(suggestions=[second])]
    )
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(generator, emit, SuggestionConfig(debounce_seconds=0))
    coordinator.add_utterance("system", "We need to assign the implementation and release date.")
    for _ in range(2):
        coordinator.context_updated([])
        assert coordinator._task is not None
        await coordinator._task

    assert [event["type"] for event in events] == [
        "suggestion.started",
        "suggestion.updated",
        "suggestion.started",
        "suggestion.updated",
    ]
    assert [event["generation_id"] for event in events] == [
        "suggestion-1",
        "suggestion-1",
        "suggestion-2",
        "suggestion-2",
    ]
    assert events[1]["suggestions"] == [first.model_dump(mode="json")]
    assert events[3]["suggestions"] == [second.model_dump(mode="json")]


@pytest.mark.anyio
async def test_stale_provider_failure_cannot_replace_newer_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class SlowFailure:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.calls = 0

        async def generate(self, _request: SuggestionRequest) -> SuggestionResponse:
            self.calls += 1
            if self.calls == 1:
                self.started.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    await self.release.wait()
                raise RuntimeError("old provider failed")
            return SuggestionResponse(
                suggestions=[Suggestion(kind="question", text="New generation succeeded.")]
            )

    generator = SlowFailure()
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(
        generator, emit, SuggestionConfig(debounce_seconds=0), session_id="session-a"
    )
    coordinator.add_utterance("system", "We need a new implementation decision.")
    logger = logging.getLogger("meeting_copilot_backend.suggestions")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level("INFO", logger="meeting_copilot_backend.suggestions"):
            coordinator.context_updated([])
            assert coordinator._task is not None
            old_task = coordinator._task
            await asyncio.wait_for(generator.started.wait(), timeout=1)
            coordinator.context_updated([])
            assert coordinator._task is not None
            await coordinator._task
            generator.release.set()
            await old_task
    finally:
        logger.removeHandler(caplog.handler)

    assert [event["type"] for event in events] == [
        "suggestion.started",
        "suggestion.started",
        "suggestion.updated",
    ]
    assert events[-1]["generation_id"] == "suggestion-2"
    assert "session=session-a generation_id=suggestion-1 state=superseded" in caplog.text
    assert "session=session-a generation_id=suggestion-2 state=completed" in caplog.text


@pytest.mark.anyio
async def test_close_invalidates_cancellation_resistant_generation() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    events: list[dict[str, object]] = []

    class SlowGenerator:
        async def generate(self, _request: SuggestionRequest) -> SuggestionResponse:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return SuggestionResponse(
                suggestions=[Suggestion(kind="question", text="Late result.")]
            )

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(SlowGenerator(), emit, SuggestionConfig(debounce_seconds=0))
    coordinator.add_utterance("system", "We need to review this later.")
    coordinator.context_updated([])
    await asyncio.wait_for(started.wait(), timeout=1)
    closing = asyncio.create_task(coordinator.close())
    await asyncio.sleep(0)
    release.set()
    await closing
    assert [event["type"] for event in events] == ["suggestion.started"]


@pytest.mark.anyio
async def test_stale_generation_cannot_emit_a_terminal_event() -> None:
    class CancellationResistantGenerator:
        def __init__(self) -> None:
            self.first_started = asyncio.Event()
            self.release_first = asyncio.Event()
            self.calls = 0

        async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
            self.calls += 1
            if self.calls == 1:
                self.first_started.set()
                try:
                    await self.release_first.wait()
                except asyncio.CancelledError:
                    await self.release_first.wait()
                return SuggestionResponse(
                    suggestions=[
                        Suggestion(
                            kind="question",
                            text="Old generation.",
                            evidence_chunk_ids=[str(request.context_results[0]["chunk_id"])],
                        )
                    ]
                )
            return SuggestionResponse(
                suggestions=[
                    Suggestion(
                        kind="question",
                        text="New generation.",
                        evidence_chunk_ids=[str(request.context_results[0]["chunk_id"])],
                    )
                ]
            )

    generator = CancellationResistantGenerator()
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(generator, emit, SuggestionConfig(debounce_seconds=0))
    coordinator.add_utterance("system", "First meaningful meeting discussion.")
    coordinator.context_updated([{"chunk_id": "old", "filename": "ORION-08"}])
    assert coordinator._task is not None
    first_task = coordinator._task
    await asyncio.wait_for(generator.first_started.wait(), timeout=1)

    coordinator.context_updated([{"chunk_id": "new", "filename": "ORION-06"}])
    assert coordinator._task is not None
    await coordinator._task
    generator.release_first.set()
    await first_task

    assert [event["type"] for event in events] == [
        "suggestion.started",
        "suggestion.started",
        "suggestion.updated",
    ]
    assert events[-1]["suggestions"][0]["text"] == "New generation."
    assert events[-1]["suggestions"][0]["evidence"] == [
        {"chunk_id": "new", "filename": "ORION-06", "section": None, "page_number": None}
    ]


@pytest.mark.anyio
async def test_sequential_generations_keep_their_own_evidence_context() -> None:
    first = Suggestion(kind="fact", text="Worker fact.", evidence_chunk_ids=["worker"])
    second = Suggestion(kind="fact", text="Storage fact.", evidence_chunk_ids=["storage", "worker"])
    generator = SequenceGenerator(
        [SuggestionResponse(suggestions=[first]), SuggestionResponse(suggestions=[second])]
    )
    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    coordinator = SuggestionCoordinator(generator, emit, SuggestionConfig(debounce_seconds=0))
    coordinator.add_utterance("system", "Discuss workers and storage.")
    for chunk_id, filename in (("worker", "ORION-08"), ("storage", "ORION-06")):
        coordinator.context_updated([{"chunk_id": chunk_id, "filename": filename}])
        assert coordinator._task is not None
        await coordinator._task

    updated = [event for event in events if event["type"] == "suggestion.updated"]
    assert [event["suggestions"][0]["evidence_chunk_ids"] for event in updated] == [
        ["worker"],
        ["storage"],
    ]
    assert [event["suggestions"][0]["evidence"][0]["filename"] for event in updated] == [
        "ORION-08",
        "ORION-06",
    ]


def test_transport_payloads_attach_captured_provenance_without_unknown_ids() -> None:
    suggestion = Suggestion(
        kind="technical_risk",
        text="The split can cause partial updates.",
        evidence_chunk_ids=["known", "unknown"],
    )

    payloads = suggestion_transport_payloads(
        [suggestion],
        [
            {
                "chunk_id": "known",
                "filename": "architecture.md",
                "section": "Transaction boundaries",
                "page_number": None,
            }
        ],
    )

    assert payloads[0]["evidence"] == [
        {
            "chunk_id": "known",
            "filename": "architecture.md",
            "section": "Transaction boundaries",
            "page_number": None,
        }
    ]
    assert payloads[0]["evidence_chunk_ids"] == ["known"]


def test_transport_keeps_distinct_chunks_from_one_document_without_content() -> None:
    suggestion = Suggestion(
        kind="fact",
        text="Both passages matter.",
        evidence_chunk_ids=["chunk-2", "chunk-1", "chunk-2", "unknown"],
    )
    context = [
        {
            "chunk_id": "chunk-1",
            "filename": "ORION-08",
            "section": "Workers",
            "text": "secret body 1",
        },
        {
            "chunk_id": "chunk-2",
            "filename": "ORION-08",
            "section": "Queue",
            "text": "secret body 2",
        },
    ]

    payload = suggestion_transport_payloads([suggestion], context)[0]

    assert payload["evidence_chunk_ids"] == ["chunk-2", "chunk-1"]
    assert [item["section"] for item in payload["evidence"]] == ["Queue", "Workers"]
    assert [item["filename"] for item in payload["evidence"]] == ["ORION-08", "ORION-08"]
    assert "secret body" not in str(payload)
