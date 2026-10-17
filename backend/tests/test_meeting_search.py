"""M19A PostgreSQL lexical search behavior on an explicit isolated test database."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, inspect

from meeting_copilot_backend import main
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    ArtifactUtterance,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import (
    MeetingHistoryRepository,
    normalize_search_query,
)
from meeting_copilot_backend.meeting_models import Meeting
from meeting_copilot_backend.meeting_search_eval import (
    failure_category,
    metrics,
    require_evaluation_database,
)
from meeting_copilot_backend.meeting_search_eval_data import MEETINGS, QUERIES, EvalQuery

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def search_database(destructive_test_database):
    sessions, engine = destructive_test_database
    async with engine.connect() as connection:
        migrated = await connection.run_sync(
            lambda sync: (
                "search_vector"
                in {column["name"] for column in inspect(sync).get_columns("meetings")}
            )
        )
    if not migrated:
        pytest.skip("Apply 0004_meeting_search to the isolated *_test DB first.")
    session_ids: list[str] = []
    try:
        yield MeetingHistoryRepository(sessions), session_ids
    finally:
        async with sessions() as session, session.begin():
            await session.execute(delete(Meeting).where(Meeting.session_id.in_(session_ids)))


async def persist(search_database, transcript: str, *, ended_at=None, artifact=None, generate=None):
    repository, session_ids = search_database
    session_id = f"m19a-test-{uuid4()}"
    session_ids.append(session_id)
    now = ended_at or datetime.now(timezone.utc)
    record = await repository.finalize(
        session_id,
        now - timedelta(minutes=10),
        now,
        [ArtifactUtterance(source="microphone", text=transcript)],
        generate_artifact=artifact is not None if generate is None else generate,
    )
    if artifact is not None:
        await repository.store_artifact(record.id, session_id, artifact)
    return session_id, record.id


def rich_artifact() -> MeetingArtifact:
    return MeetingArtifact(
        summary="Operational readiness for the object store.",
        decisions=[ArtifactTextItem(text="Require a MinIO checksum.")],
        action_items=[
            ArtifactActionItem(text="Review upload procedure.", owner="Alex", due="Friday")
        ],
        unresolved_questions=[ArtifactTextItem(text="Who owns retention review?")],
    )


async def test_transcript_and_all_artifact_fields_are_searchable(search_database) -> None:
    repository, _ = search_database
    session_id, meeting_id = await persist(
        search_database,
        "Redis workers process queue jobs.",
        generate=True,
    )
    assert [item.id for item in await repository.search_meetings("queue", 10, 0)] == [meeting_id]
    assert await repository.search_meetings("checksum", 10, 0) == []
    await repository.store_artifact(meeting_id, session_id, rich_artifact())
    for query in ("operational", "checksum", "upload", "Alex", "Friday", "retention"):
        assert meeting_id in [item.id for item in await repository.search_meetings(query, 10, 0)]
    result = (await repository.search_meetings("What did we decide about MinIO?", 10, 0))[0]
    assert result.id == meeting_id
    assert result.summary_preview == "Operational readiness for the object store."
    assert "transcript" not in result.model_dump()


async def test_failed_artifact_russian_search_and_unrelated_exclusion(search_database) -> None:
    repository, _ = search_database
    failed_session, failed_id = await persist(
        search_database, "Celery worker broke during deployment.", generate=True
    )
    await repository.mark_artifact_failed(failed_id, failed_session)
    _, russian_id = await persist(
        search_database,
        "Проверка здоровья сервиса использует PostgreSQL.",
        artifact=MeetingArtifact(summary="Состояние системы и проверка здоровья."),
    )
    _, unrelated_id = await persist(search_database, "The design team chose a blue palette.")
    assert failed_id in [item.id for item in await repository.search_meetings("Celery", 10, 0)]
    assert russian_id in [item.id for item in await repository.search_meetings("здоровья", 10, 0)]
    assert unrelated_id not in [
        item.id for item in await repository.search_meetings("здоровья", 10, 0)
    ]
    assert await repository.search_meetings("::: !!! ...", 10, 0) == []
    assert await repository.search_meetings("quantum spaceship", 10, 0) == []


async def test_deterministic_ranking_pagination_and_detail_route(
    search_database, monkeypatch
) -> None:
    repository, _ = search_database
    now = datetime.now(timezone.utc)
    _, first_id = await persist(search_database, "tiephrase", ended_at=now)
    _, second_id = await persist(search_database, "tiephrase", ended_at=now)
    expected = sorted((first_id, second_id), reverse=True)
    assert [item.id for item in await repository.search_meetings("tiephrase", 10, 0)] == expected
    assert [item.id for item in await repository.search_meetings("tiephrase", 1, 1)] == expected[1:]

    monkeypatch.setattr(main, "meeting_history", repository)
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.get("/api/meetings/search?q=tiephrase&limit=1&offset=0")
        assert response.status_code == 200
        assert response.json()[0]["id"] == str(expected[0])
        assert "transcript" not in response.json()[0]
        detail = await client.get(f"/api/meetings/{expected[0]}")
        assert detail.status_code == 200
        assert detail.json()["transcript"][0]["text"] == "tiephrase"


async def test_artifact_weight_outranks_transcript_match(search_database) -> None:
    repository, _ = search_database
    now = datetime.now(timezone.utc)
    _, transcript_id = await persist(
        search_database, "priorityterm appears in accepted speech.", ended_at=now
    )
    _, artifact_id = await persist(
        search_database,
        "The team discussed another topic.",
        ended_at=now - timedelta(days=1),
        artifact=MeetingArtifact(
            summary="A separate plan was discussed.",
            decisions=[ArtifactTextItem(text="Choose priorityterm for the rollout.")],
        ),
    )
    results = await repository.search_meetings("priorityterm", 10, 0)
    assert [item.id for item in results[:2]] == [artifact_id, transcript_id]


def test_blank_bounds_and_normal_query_parsing(monkeypatch) -> None:
    class FakeHistory:
        async def search_meetings(self, query, limit, offset):
            if not query.strip():
                raise ValueError("Search query must not be blank.")
            assert (query, limit, offset) == ("Redis", 20, 0)
            return []

    monkeypatch.setattr(main, "meeting_history", FakeHistory())
    client = TestClient(main.app)
    assert client.get("/api/meetings/search?q=Redis").json() == []
    assert client.get("/api/meetings/search?q=%20%20").status_code == 422
    assert client.get("/api/meetings/search?q=Redis&limit=0").status_code == 422
    assert client.get("/api/meetings/search?q=Redis&limit=101").status_code == 422
    assert client.get("/api/meetings/search?q=Redis&offset=-1").status_code == 422
    assert normalize_search_query("What did we decide about MinIO?") == "minio"
    assert normalize_search_query("проверка здоровья") == "проверка здоровья"
    with pytest.raises(ValueError, match="blank"):
        normalize_search_query(" \n ")


def test_eval_fixture_and_guard_are_fixed() -> None:
    assert len(MEETINGS) == 24 and len(QUERIES) == 38
    assert {item.language for item in MEETINGS} == {"en", "ru"}
    assert any(item.kind == "paraphrase" for item in QUERIES)
    assert any(not item.relevant for item in QUERIES)
    keys = {item.key for item in MEETINGS}
    assert all(set(item.relevant) <= keys for item in QUERIES)
    with pytest.raises(ValueError, match=r"\*_test"):
        require_evaluation_database("postgresql+asyncpg://localhost/meeting_copilot")
    sample = EvalQuery("x", "en", "no_answer", "none", ())
    assert failure_category(sample, ["M01"]) == "expected-no-result failure"
    assert metrics([])["query_count"] == 0
