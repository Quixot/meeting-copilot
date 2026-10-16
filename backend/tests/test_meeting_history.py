"""M18B history contract; DB tests require an explicit migrated *_test database."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from conftest import require_destructive_test_database
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, inspect, select

from meeting_copilot_backend import main
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    ArtifactUtterance,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import MeetingHistoryRepository
from meeting_copilot_backend.meeting_models import (
    Meeting,
    MeetingUtterance,
    PersistedMeetingArtifact,
)

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def history_database(destructive_test_database):
    sessions, engine = destructive_test_database
    async with engine.connect() as connection:
        present = await connection.run_sync(
            lambda sync_connection: inspect(sync_connection).has_table("meetings")
        )
    if not present:
        pytest.skip("Apply 0003_meeting_history to the isolated *_test DB first.")
    created_sessions: list[str] = []
    try:
        yield MeetingHistoryRepository(sessions), sessions, created_sessions
    finally:
        async with sessions() as session, session.begin():
            await session.execute(delete(Meeting).where(Meeting.session_id.in_(created_sessions)))


def sample_utterances() -> list[ArtifactUtterance]:
    return [
        ArtifactUtterance(source="system", text="Use Redis for the worker queue."),
        ArtifactUtterance(source="microphone", text="Alex will update the queue by Friday."),
    ]


def sample_artifact() -> MeetingArtifact:
    return MeetingArtifact(
        summary="The team chose Redis.",
        decisions=[ArtifactTextItem(text="Use Redis.")],
        action_items=[ArtifactActionItem(text="Update queue.", owner=None, due=None)],
        unresolved_questions=[],
    )


async def create_meeting(history_database, *, ended_at=None, utterances=None, generate=True):
    repo, _, created_sessions = history_database
    session_id = str(uuid4())
    created_sessions.append(session_id)
    now = ended_at or datetime.now(timezone.utc)
    record = await repo.finalize(
        session_id,
        now - timedelta(minutes=5),
        now,
        sample_utterances() if utterances is None else utterances,
        generate_artifact=generate,
    )
    return session_id, record


async def test_persist_order_idempotency_and_raw_transcript(history_database, monkeypatch) -> None:
    repo, sessions, _ = history_database
    utterances = sample_utterances()
    session_id, first = await create_meeting(history_database, utterances=utterances)
    second = await repo.finalize(
        session_id,
        datetime.now(timezone.utc),
        datetime.now(timezone.utc),
        [ArtifactUtterance(source="system", text="retrieval repair text must not replace raw")],
        generate_artifact=True,
    )
    detail = await repo.get_meeting(first.id)

    assert first.created and not second.created and second.id == first.id
    assert detail is not None
    assert [(item.sequence, item.source, item.text) for item in detail.transcript] == [
        (0, "system", utterances[0].text),
        (1, "microphone", utterances[1].text),
    ]
    async with sessions() as session:
        assert (
            len(
                (
                    await session.scalars(
                        select(MeetingUtterance).where(MeetingUtterance.meeting_id == first.id)
                    )
                ).all()
            )
            == 2
        )
    monkeypatch.setattr(main, "meeting_history", repo)
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.get(f"/api/meetings/{first.id}")
    assert response.status_code == 200
    assert [item["text"] for item in response.json()["transcript"]] == [
        utterances[0].text,
        utterances[1].text,
    ]


async def test_artifact_success_nullable_fields_and_failure_preserves_transcript(
    history_database,
) -> None:
    repo, _, _ = history_database
    ready_session, ready = await create_meeting(history_database)
    await repo.store_artifact(ready.id, ready_session, sample_artifact())
    await repo.store_artifact(ready.id, ready_session, sample_artifact())
    await repo.mark_artifact_failed(ready.id, "another-session")
    detail = await repo.get_meeting(ready.id)
    assert detail is not None and detail.artifact_status == "ready"
    assert detail.artifact is not None
    assert detail.artifact.action_items[0].owner is None
    assert detail.artifact.action_items[0].due is None
    assert (await repo.get_meeting(ready.id)).artifact_status == "ready"

    other_session, other = await create_meeting(history_database)
    await repo.store_artifact(other.id, ready_session, sample_artifact())
    await repo.mark_artifact_failed(other.id, ready_session)
    assert (await repo.get_meeting(other.id)).artifact_status == "generating"
    await repo.mark_artifact_failed(other.id, other_session)

    failed_session, failed = await create_meeting(history_database)
    await repo.mark_artifact_failed(failed.id, failed_session)
    failed_detail = await repo.get_meeting(failed.id)
    assert failed_detail is not None and failed_detail.artifact_status == "failed"
    assert len(failed_detail.transcript) == 2 and failed_detail.artifact is None
    await repo.store_artifact(failed.id, failed_session, sample_artifact())
    assert (await repo.get_meeting(failed.id)).artifact_status == "failed"


async def test_list_newest_first_and_delete_cascades(history_database) -> None:
    repo, sessions, _ = history_database
    now = datetime.now(timezone.utc)
    _, older = await create_meeting(history_database, ended_at=now - timedelta(days=1))
    newer_session, newer = await create_meeting(history_database, ended_at=now)
    await repo.store_artifact(newer.id, newer_session, sample_artifact())
    listed = await repo.list_meetings(100, 0)
    ids = [item.id for item in listed]
    assert ids.index(newer.id) < ids.index(older.id)
    assert await repo.list_meetings(1, 0) == listed[:1]
    assert await repo.list_meetings(1, 1) == listed[1:2]

    async with sessions() as session, session.begin():
        await session.execute(delete(Meeting).where(Meeting.id == newer.id))
    assert await repo.get_meeting(newer.id) is None
    async with sessions() as session:
        assert (
            await session.scalars(
                select(MeetingUtterance).where(MeetingUtterance.meeting_id == newer.id)
            )
        ).all() == []
        assert await session.get(PersistedMeetingArtifact, newer.id) is None


def test_database_guard_rejects_normal_development_database() -> None:
    with pytest.raises(ValueError, match="ending in '_test'"):
        require_destructive_test_database("postgresql+asyncpg://localhost/meeting_copilot")


def test_history_api_bounds_and_missing_meeting(monkeypatch) -> None:
    class FakeHistory:
        async def list_meetings(self, limit: int, offset: int):
            assert (limit, offset) == (2, 1)
            return []

        async def get_meeting(self, _meeting_id):
            return None

    monkeypatch.setattr(main, "meeting_history", FakeHistory())
    client = TestClient(main.app)
    assert client.get("/api/meetings?limit=2&offset=1").json() == []
    assert client.get("/api/meetings?limit=0").status_code == 422
    assert client.get("/api/meetings?limit=101").status_code == 422
    assert client.get("/api/meetings?offset=-1").status_code == 422
    assert client.get("/api/meetings?offset=10001").status_code == 422
    assert client.get(f"/api/meetings/{uuid4()}").status_code == 404
