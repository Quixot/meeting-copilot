"""Deterministic meeting Skill snapshot and activation tests."""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
from typing import Awaitable, Callable
from uuid import uuid4

import pytest

from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.skills import ActiveSkill
from meeting_copilot_backend.suggestions import (
    Suggestion,
    SuggestionConfig,
    SuggestionRequest,
    SuggestionResponse,
)

pytestmark = pytest.mark.anyio

Resolver = Callable[[list[str]], Awaitable[tuple[ActiveSkill, ...]]]


def anyio_backend() -> str:
    return "asyncio"


def skill(name: str) -> ActiveSkill:
    return ActiveSkill(
        id=str(uuid4()),
        name=name,
        description=f"{name} guidance",
        version="1",
        instructions=f"Apply {name} only to the current meeting.",
    )


async def emit(_event: dict[str, object]) -> None:
    return None


async def test_session_retriever_receives_optional_repair_provider_and_timeout() -> None:
    provider = object()
    registry = MeetingSessionRegistry(object(), repair=provider, repair_timeout_seconds=7)
    session_id = str(uuid4())
    connection = object()
    context = registry.activate(session_id, "microphone", connection, emit)

    assert context._repair is provider
    assert context._repair_timeout_seconds == 7
    await registry.deactivate(session_id, "microphone", connection)


async def test_suggestion_delivery_stays_with_its_meeting_session() -> None:
    registry = MeetingSessionRegistry(object())
    first_id = str(uuid4())
    second_id = str(uuid4())
    first_connection = object()
    second_connection = object()
    first_events: list[dict[str, object]] = []
    second_events: list[dict[str, object]] = []

    async def emit_first(event: dict[str, object]) -> None:
        first_events.append(event)

    async def emit_second(event: dict[str, object]) -> None:
        second_events.append(event)

    registry.activate(first_id, "microphone", first_connection, emit_first)
    registry.activate(second_id, "microphone", second_connection, emit_second)
    assert registry._sessions[first_id].suggestions._session_id == first_id
    assert registry._sessions[second_id].suggestions._session_id == second_id

    first_event = {"type": "suggestion.started", "generation_id": "suggestion-1"}
    second_event = {
        "type": "suggestion.updated",
        "generation_id": "suggestion-1",
        "suggestions": [],
    }
    await registry._emit(first_id, first_event)
    await registry._emit(second_id, second_event)
    assert first_events == [first_event]
    assert second_events == [second_event]

    await registry.deactivate(first_id, "microphone", first_connection)
    await registry.deactivate(second_id, "microphone", second_connection)


async def activate(
    registry: MeetingSessionRegistry,
    session_id: str,
    source: str,
    connection: object,
    selected: list[str],
    resolver: Resolver,
):
    return await registry.activate_with_skills(
        session_id,
        source,
        connection,
        emit,
        selected,
        resolver,
    )


@pytest.mark.parametrize("count", [0, 1, 3])
async def test_session_stores_immutable_ordered_active_skill_snapshots(count: int) -> None:
    snapshots = tuple(skill(f"Skill {index}") for index in range(count))
    calls: list[list[str]] = []

    async def resolver(ids: list[str]) -> tuple[ActiveSkill, ...]:
        calls.append(ids)
        return snapshots

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    connection = object()
    await activate(
        registry,
        session_id,
        "microphone",
        connection,
        [item.id for item in snapshots],
        resolver,
    )

    state = registry._sessions[session_id]
    assert calls == [[item.id for item in snapshots]]
    assert state.active_skills is snapshots
    assert state.active_skill_ids == tuple(item.id for item in snapshots)
    assert all(type(item) is ActiveSkill for item in state.active_skills)
    assert state.suggestions._active_skills is snapshots
    if snapshots:
        with pytest.raises(FrozenInstanceError):
            snapshots[0].name = "Changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        state.active_skill_ids[0] = "changed"  # type: ignore[index]

    await registry.deactivate(session_id, "microphone", connection)


async def test_first_source_resolution_failure_leaves_no_partial_session() -> None:
    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    connection = object()

    async def resolver(_ids: list[str]) -> tuple[ActiveSkill, ...]:
        raise ValueError("One or more active Skills no longer exist.")

    with pytest.raises(ValueError, match="no longer exist"):
        await activate(registry, session_id, "microphone", connection, [str(uuid4())], resolver)

    assert session_id not in registry._sessions


async def test_matching_second_source_reuses_the_authoritative_snapshot() -> None:
    snapshots = (skill("Architecture"), skill("Interview"))
    calls = 0

    async def resolver(_ids: list[str]) -> tuple[ActiveSkill, ...]:
        nonlocal calls
        calls += 1
        return snapshots

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    microphone = object()
    system = object()
    selected = [item.id for item in snapshots]
    first = await activate(registry, session_id, "microphone", microphone, selected, resolver)
    second = await activate(registry, session_id, "system", system, selected, resolver)

    state = registry._sessions[session_id]
    assert first is second is state.retriever
    assert calls == 1
    assert state.active_skills is snapshots
    assert state.active_skill_ids == tuple(selected)
    assert len(state.connections) == 2

    await registry.deactivate(session_id, "microphone", microphone)
    await registry.deactivate(session_id, "system", system)


async def test_conflicting_second_source_preserves_first_selection_and_can_retry() -> None:
    first_snapshot = (skill("First"),)
    second_snapshot = (skill("Second"),)

    async def resolver(ids: list[str]) -> tuple[ActiveSkill, ...]:
        return first_snapshot if ids == [first_snapshot[0].id] else second_snapshot

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    microphone = object()
    rejected_system = object()
    system = object()
    await activate(
        registry,
        session_id,
        "microphone",
        microphone,
        [first_snapshot[0].id],
        resolver,
    )

    with pytest.raises(ValueError, match="different Skill selection"):
        await activate(
            registry,
            session_id,
            "system",
            rejected_system,
            [second_snapshot[0].id],
            resolver,
        )

    state = registry._sessions[session_id]
    assert state.active_skills is first_snapshot
    assert len(state.connections) == 1
    await activate(
        registry,
        session_id,
        "system",
        system,
        [first_snapshot[0].id],
        resolver,
    )
    assert len(state.connections) == 2

    await registry.deactivate(session_id, "microphone", microphone)
    await registry.deactivate(session_id, "system", system)


async def test_same_selection_first_activation_race_resolves_once() -> None:
    snapshots = (skill("Shared"),)
    resolver_entered = asyncio.Event()
    allow_resolution = asyncio.Event()
    calls: list[list[str]] = []

    async def resolver(ids: list[str]) -> tuple[ActiveSkill, ...]:
        calls.append(ids)
        resolver_entered.set()
        await allow_resolution.wait()
        return snapshots

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    selected = [snapshots[0].id]
    microphone = object()
    system = object()
    first_task = asyncio.create_task(
        activate(registry, session_id, "microphone", microphone, selected, resolver)
    )
    await asyncio.wait_for(resolver_entered.wait(), timeout=1)
    second_task = asyncio.create_task(
        activate(registry, session_id, "system", system, selected, resolver)
    )
    allow_resolution.set()
    first, second = await asyncio.gather(first_task, second_task)

    state = registry._sessions[session_id]
    assert calls == [selected]
    assert first is second is state.retriever
    assert state.active_skills is snapshots
    assert len(state.connections) == 2

    await registry.deactivate(session_id, "microphone", microphone)
    await registry.deactivate(session_id, "system", system)


async def test_conflicting_first_activation_race_keeps_one_consistent_selection() -> None:
    first_snapshot = (skill("Architecture"),)
    second_snapshot = (skill("Interview"),)
    resolver_entered = asyncio.Event()
    allow_resolution = asyncio.Event()
    calls: list[list[str]] = []

    async def resolver(ids: list[str]) -> tuple[ActiveSkill, ...]:
        calls.append(ids)
        resolver_entered.set()
        await allow_resolution.wait()
        return first_snapshot if ids == [first_snapshot[0].id] else second_snapshot

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    microphone = object()
    system = object()
    first_task = asyncio.create_task(
        activate(
            registry,
            session_id,
            "microphone",
            microphone,
            [first_snapshot[0].id],
            resolver,
        )
    )
    await asyncio.wait_for(resolver_entered.wait(), timeout=1)
    second_task = asyncio.create_task(
        activate(
            registry,
            session_id,
            "system",
            system,
            [second_snapshot[0].id],
            resolver,
        )
    )
    allow_resolution.set()
    results = await asyncio.gather(first_task, second_task, return_exceptions=True)

    successes = [result for result in results if not isinstance(result, Exception)]
    failures = [result for result in results if isinstance(result, Exception)]
    state = registry._sessions[session_id]
    assert len(successes) == len(failures) == 1
    assert isinstance(failures[0], ValueError)
    assert state.active_skill_ids in {
        (first_snapshot[0].id,),
        (second_snapshot[0].id,),
    }
    assert state.active_skills in {first_snapshot, second_snapshot}
    assert len(state.connections) == 1

    connection = microphone if state.active_skill_ids == (first_snapshot[0].id,) else system
    await registry.deactivate(session_id, "source", connection)


async def test_cleanup_retains_snapshot_until_final_source_and_keeps_skill_rows_out_of_scope() -> (
    None
):
    snapshots = (skill("Stable"),)

    async def resolver(_ids: list[str]) -> tuple[ActiveSkill, ...]:
        return snapshots

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    microphone = object()
    system = object()
    await activate(registry, session_id, "microphone", microphone, [snapshots[0].id], resolver)
    await activate(registry, session_id, "system", system, [snapshots[0].id], resolver)

    await registry.deactivate(session_id, "microphone", microphone)
    assert registry._sessions[session_id].active_skills is snapshots
    assert len(registry._sessions[session_id].connections) == 1
    await registry.deactivate(session_id, "system", system)
    assert session_id not in registry._sessions


class CaptureGenerator:
    def __init__(self) -> None:
        self.requests: list[SuggestionRequest] = []

    async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
        self.requests.append(request)
        return SuggestionResponse(
            suggestions=[Suggestion(kind="question", text="What is the next implementation step?")]
        )


async def test_coordinator_receives_the_exact_session_skill_snapshot_without_database_access() -> (
    None
):
    snapshots = (skill("Architecture"), skill("Interview"))

    async def resolver(_ids: list[str]) -> tuple[ActiveSkill, ...]:
        return snapshots

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    connection = object()
    await activate(
        registry,
        session_id,
        "microphone",
        connection,
        [item.id for item in snapshots],
        resolver,
    )
    state = registry._sessions[session_id]
    generator = CaptureGenerator()
    state.suggestions._generator = generator
    state.suggestions._config = SuggestionConfig(debounce_seconds=0)
    registry.add_utterance(
        session_id, "microphone", "We should decide the next implementation step."
    )
    state.suggestions.context_updated([])
    assert state.suggestions._task is not None
    await state.suggestions._task

    assert generator.requests[0].active_skills == snapshots
    assert [item.id for item in generator.requests[0].active_skills] == [
        item.id for item in snapshots
    ]
    assert state.suggestions._active_skills is snapshots
    await registry.deactivate(session_id, "microphone", connection)


async def test_canonical_duplicate_skill_ids_are_rejected_before_resolution() -> None:
    registry = MeetingSessionRegistry(object())
    session_id = str(uuid4())
    skill_id = str(uuid4())

    async def resolver(_ids: list[str]) -> tuple[ActiveSkill, ...]:
        raise AssertionError("Duplicate Skill IDs must not be resolved.")

    with pytest.raises(ValueError, match="duplicates"):
        await activate(
            registry,
            session_id,
            "microphone",
            object(),
            [skill_id, skill_id.upper()],
            resolver,
        )

    assert session_id not in registry._sessions
