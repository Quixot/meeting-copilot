"""M20 persistence, API, and backfill on an explicit disposable *_test database."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, inspect, select, update

from meeting_copilot_backend import main
from meeting_copilot_backend.action_items import ActionItemRepository
from meeting_copilot_backend.action_items_backfill import checked_database_url
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactConfig,
    ArtifactUtterance,
    MeetingArtifact,
    MeetingArtifactCoordinator,
)
from meeting_copilot_backend.meeting_history import MeetingHistoryRepository
from meeting_copilot_backend.meeting_models import (
    Meeting,
    MeetingActionItem,
    MeetingUtterance,
    PersistedMeetingArtifact,
)

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def action_database(destructive_test_database, monkeypatch):
    sessions, engine = destructive_test_database
    async with engine.connect() as connection:
        migrated = await connection.run_sync(
            lambda sync: inspect(sync).has_table("meeting_action_items")
        )
    if not migrated:
        pytest.skip("Apply additive migration 0005 to the explicit *_test database first.")
    history = MeetingHistoryRepository(sessions)
    actions = ActionItemRepository(sessions)
    monkeypatch.setattr(main, "action_items", actions)
    ids: list[str] = []
    try:
        yield history, actions, sessions, ids, engine
    finally:
        if ids:
            async with sessions() as session, session.begin():
                await session.execute(delete(Meeting).where(Meeting.session_id.in_(ids)))


async def meeting(action_database, *, ended_at=None):
    history, _actions, _sessions, ids, _engine = action_database
    session_id = f"m20-test-{uuid4()}"
    ids.append(session_id)
    ended = ended_at or datetime.now(timezone.utc)
    persisted = await history.finalize(
        session_id,
        ended - timedelta(minutes=10),
        ended,
        [ArtifactUtterance(source="microphone", text="Accepted raw meeting speech.")],
        generate_artifact=True,
    )
    return session_id, persisted.id


def two_actions() -> MeetingArtifact:
    return MeetingArtifact(
        summary="Tasks were agreed.",
        action_items=[
            ArtifactActionItem(text="Update Redis concurrency", owner="Alex", due="Friday"),
            ArtifactActionItem(text="Review MinIO retention"),
        ],
    )


async def test_ready_artifact_api_filters_transitions_and_source(action_database) -> None:
    history, actions, _sessions, _ids, _engine = action_database
    session_id, meeting_id = await meeting(action_database)
    await history.store_artifact(meeting_id, session_id, two_actions())
    await history.store_artifact(meeting_id, session_id, two_actions())
    assert len(await actions.list_items("all")) == 2

    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.get("/api/action-items")
        assert response.status_code == 200
        items = response.json()
        assert [item["source_index"] for item in items] == [0, 1]
        assert [item["text"] for item in items] == [
            "Update Redis concurrency",
            "Review MinIO retention",
        ]
        assert items[0]["owner"] == "Alex" and items[0]["due"] == "Friday"
        assert items[1]["owner"] is None and items[1]["due"] is None
        assert items[0]["meeting_id"] == str(meeting_id)
        assert items[0]["source_meeting_title"]
        assert items[0]["source_meeting_ended_at"]
        assert items[0]["status"] == "open" and items[0]["completed_at"] is None
        assert len((await client.get("/api/action-items?status=all")).json()) == 2
        assert (await client.get("/api/action-items?status=completed")).json() == []
        assert len((await client.get("/api/action-items?limit=1&offset=1")).json()) == 1
        assert (await client.get("/api/action-items?status=invalid")).status_code == 422
        assert (await client.get("/api/action-items?limit=0")).status_code == 422
        assert (
            await client.patch(f"/api/action-items/{items[0]['id']}", json={"status": "invalid"})
        ).status_code == 422
        assert (
            await client.patch(
                f"/api/action-items/{items[0]['id']}", json={"status": "open", "text": "edit"}
            )
        ).status_code == 422
        assert (
            await client.patch(f"/api/action-items/{uuid4()}", json={"status": "completed"})
        ).status_code == 404

        completed = (
            await client.patch(f"/api/action-items/{items[0]['id']}", json={"status": "completed"})
        ).json()
        assert completed["status"] == "completed" and completed["completed_at"] is not None
        assert completed["text"] == items[0]["text"]
        assert [
            item["id"] for item in (await client.get("/api/action-items?status=completed")).json()
        ] == [items[0]["id"]]
        assert [item["id"] for item in (await client.get("/api/action-items")).json()] == [
            items[1]["id"]
        ]
        repeated = (
            await client.patch(f"/api/action-items/{items[0]['id']}", json={"status": "completed"})
        ).json()
        assert repeated["completed_at"] == completed["completed_at"]
        reopened = (
            await client.patch(f"/api/action-items/{items[0]['id']}", json={"status": "open"})
        ).json()
        assert reopened["completed_at"] is None
        assert len((await client.get("/api/action-items")).json()) == 2


async def test_zero_failed_duplicate_finalization_order_and_cascade(action_database) -> None:
    history, actions, sessions, _ids, _engine = action_database
    old_session, old_id = await meeting(
        action_database, ended_at=datetime.now(timezone.utc) - timedelta(days=1)
    )
    await history.store_artifact(old_id, old_session, two_actions())
    empty_session, empty_id = await meeting(action_database)
    await history.store_artifact(empty_id, empty_session, MeetingArtifact(summary="No tasks."))
    failed_session, failed_id = await meeting(action_database)
    await history.mark_artifact_failed(failed_id, failed_session)
    assert len(await actions.list_items("all")) == 2
    repeated = await history.finalize(
        old_session,
        datetime.now(timezone.utc),
        datetime.now(timezone.utc),
        [],
        generate_artifact=True,
    )
    assert repeated.id == old_id and not repeated.created
    await history.store_artifact(old_id, old_session, two_actions())
    assert [item.source_index for item in await actions.list_items("all")] == [0, 1]
    async with sessions() as session, session.begin():
        await session.execute(delete(Meeting).where(Meeting.id == old_id))
    async with sessions() as session:
        assert (
            await session.scalars(
                select(MeetingActionItem).where(MeetingActionItem.meeting_id == old_id)
            )
        ).all() == []


async def test_historical_backfill_is_idempotent_and_keeps_user_status(action_database) -> None:
    _history, actions, sessions, _ids, _engine = action_database
    _session_id, meeting_id = await meeting(action_database)
    async with sessions() as session, session.begin():
        await session.execute(
            update(Meeting).where(Meeting.id == meeting_id).values(artifact_status="ready")
        )
        session.add(
            PersistedMeetingArtifact(meeting_id=meeting_id, **two_actions().model_dump(mode="json"))
        )
    assert await actions.backfill() == (2, 0)
    first = (await actions.list_items("all"))[0]
    await actions.update_status(first.id, "completed")
    assert await actions.backfill() == (0, 2)
    assert len(await actions.list_items("all")) == 2
    assert (await actions.list_items("completed"))[0].id == first.id


async def test_materialization_failure_rolls_back_artifact_but_keeps_transcript(
    action_database, monkeypatch
) -> None:
    history, _actions, sessions, _ids, _engine = action_database
    session_id, meeting_id = await meeting(action_database)

    async def broken(_session, _meeting_id, _artifact):
        raise RuntimeError("simulated action insert failure")

    monkeypatch.setattr(history._actions, "materialize", broken)

    class Provider:
        async def generate(self, _request):
            return two_actions()

    events: list[dict] = []

    async def emit(event):
        events.append(event)

    coordinator = MeetingArtifactCoordinator(Provider(), ArtifactConfig(minimum_words=1))
    await coordinator.complete(
        session_id,
        [ArtifactUtterance(source="microphone", text="Accepted raw meeting speech.")],
        emit,
        on_ready=lambda artifact: history.store_artifact(meeting_id, session_id, artifact),
        on_failed=lambda: history.mark_artifact_failed(meeting_id, session_id),
    )
    async with sessions() as session:
        source = await session.get(Meeting, meeting_id)
        assert source is not None and source.artifact_status == "failed"
        assert await session.get(PersistedMeetingArtifact, meeting_id) is None
        assert (
            await session.scalars(
                select(MeetingUtterance).where(MeetingUtterance.meeting_id == meeting_id)
            )
        ).all()
        assert (
            await session.scalars(
                select(MeetingActionItem).where(MeetingActionItem.meeting_id == meeting_id)
            )
        ).all() == []
    assert events[-1]["type"] == "meeting.artifact.error"


async def test_newer_meeting_precedes_older_with_stable_source_index(action_database) -> None:
    history, actions, _sessions, _ids, _engine = action_database
    old_session, old_id = await meeting(
        action_database, ended_at=datetime.now(timezone.utc) - timedelta(days=2)
    )
    new_session, new_id = await meeting(action_database)
    await history.store_artifact(old_id, old_session, two_actions())
    await history.store_artifact(new_id, new_session, two_actions())
    assert [(item.meeting_id, item.source_index) for item in await actions.list_items("all")] == [
        (new_id, 0),
        (new_id, 1),
        (old_id, 0),
        (old_id, 1),
    ]


async def test_additive_schema_has_cascade_unique_source_and_status_checks(action_database) -> None:
    _history, _actions, _sessions, _ids, engine = action_database
    async with engine.connect() as connection:
        foreign_keys, uniques, checks = await connection.run_sync(
            lambda sync: (
                inspect(sync).get_foreign_keys("meeting_action_items"),
                inspect(sync).get_unique_constraints("meeting_action_items"),
                inspect(sync).get_check_constraints("meeting_action_items"),
            )
        )
    assert any(
        key["referred_table"] == "meetings" and key["options"].get("ondelete") == "CASCADE"
        for key in foreign_keys
    )
    assert any(set(key["column_names"]) == {"meeting_id", "source_index"} for key in uniques)
    assert any("completed" in key["sqltext"] and "open" in key["sqltext"] for key in checks)


def test_backfill_requires_explicit_test_target_by_default() -> None:
    with pytest.raises(ValueError, match="valid explicit"):
        checked_database_url("not-a-url", False)
    with pytest.raises(ValueError, match="Non-test"):
        checked_database_url("postgresql+asyncpg://localhost/meeting_copilot", False)
    assert checked_database_url(
        "postgresql+asyncpg://localhost/meeting_copilot_test", False
    ).endswith("meeting_copilot_test")
