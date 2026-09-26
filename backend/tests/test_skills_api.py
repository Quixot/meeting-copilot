"""Database-backed API tests for reusable Skills.

These tests deliberately require an explicitly configured PostgreSQL test database.
They never use the shared development database or initialise embedding infrastructure.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from meeting_copilot_backend import main
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk, Skill
from meeting_copilot_backend.skills import MAX_SKILL_BYTES

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


def configured_test_database_url() -> str:
    """Return DATABASE_URL only when it clearly targets a disposable test database."""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "Skills API integration tests require DATABASE_URL for an isolated test database."
        )

    database_name = urlsplit(database_url).path.removeprefix("/")
    if not database_name.endswith("_test"):
        raise RuntimeError(
            "Refusing Skills API database cleanup: DATABASE_URL must name a database ending in "
            "'_test'."
        )
    return database_url


@pytest.fixture
async def skills_api() -> AsyncIterator[tuple[TestClient, async_sessionmaker[AsyncSession]]]:
    """Provide the API with an isolated async PostgreSQL session factory."""
    engine = create_async_engine(configured_test_database_url(), poolclass=NullPool)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async def override_get_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    main.app.dependency_overrides[main.get_session] = override_get_session
    async with session_factory() as session:
        await session.execute(text("TRUNCATE skills, document_chunks, documents CASCADE"))
        await session.commit()

    client = TestClient(main.app)
    try:
        yield client, session_factory
    finally:
        client.close()
        main.app.dependency_overrides.pop(main.get_session, None)
        async with session_factory() as session:
            await session.execute(text("TRUNCATE skills, document_chunks, documents CASCADE"))
            await session.commit()
        await engine.dispose()


def upload(client: TestClient, filename: str, content: bytes):
    return client.post(
        "/api/skills/upload",
        files={"file": (filename, content, "text/markdown")},
    )


async def test_skill_upload_list_detail_and_delete(skills_api) -> None:
    client, session_factory = skills_api
    detailed = upload(
        client,
        "technical-review.md",
        b"---\nname: Technical reviewer\ndescription: Surface implementation risks\n"
        b"version: 1.2\n---\n\n# Review\nUse evidence before suggesting a change.",
    )

    assert detailed.status_code == 200
    skill = detailed.json()
    assert skill["name"] == "Technical reviewer"
    assert skill["description"] == "Surface implementation risks"
    assert skill["version"] == "1.2"
    assert skill["source_filename"] == "technical-review.md"
    assert skill["instructions"] == "# Review\nUse evidence before suggesting a change."
    assert "content_sha256" not in skill
    assert "updated_at" not in skill

    plain = upload(client, "interview-helper.md", b"Ask concise follow-up questions.")
    assert plain.status_code == 200
    assert plain.json()["name"] == "interview-helper"
    assert plain.json()["description"] is None
    assert plain.json()["version"] is None

    async with session_factory() as session:
        await session.execute(
            text("UPDATE skills SET created_at = TIMESTAMPTZ '2026-01-01 00:00:00+00'")
        )
        await session.commit()

    listed = client.get("/api/skills")
    assert listed.status_code == 200
    list_items = listed.json()
    assert {item["id"] for item in list_items} == {skill["id"], plain.json()["id"]}
    assert [item["id"] for item in list_items] == sorted(
        (skill["id"], plain.json()["id"]), reverse=True
    )
    assert all("instructions" not in item for item in list_items)
    assert all("content_sha256" not in item for item in list_items)

    retrieved = client.get(f"/api/skills/{skill['id']}")
    assert retrieved.status_code == 200
    assert retrieved.json()["instructions"] == skill["instructions"]

    deleted = client.delete(f"/api/skills/{skill['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/skills/{skill['id']}").status_code == 404
    assert client.delete(f"/api/skills/{uuid.uuid4()}").status_code == 404
    assert client.get("/api/skills/not-a-uuid").status_code == 422
    assert client.delete("/api/skills/not-a-uuid").status_code == 422
    assert [item["id"] for item in client.get("/api/skills").json()] == [plain.json()["id"]]


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("broken.md", b"---\nname: [\n---\ntext", "front matter"),
        ("not-markdown.txt", b"text", "Markdown"),
        ("empty.md", b"---\nname: Empty\n---\n  ", "must not be empty"),
        ("large.md", b"x" * (MAX_SKILL_BYTES + 1), "64 KiB"),
        ("long.md", b"---\nname: " + b"x" * 121 + b"\n---\ntext", "120"),
    ],
)
async def test_skill_upload_validation_errors_are_clean(
    skills_api, filename: str, content: bytes, message: str
) -> None:
    client, _ = skills_api

    response = upload(client, filename, content)

    assert response.status_code == 400
    assert message.lower() in response.json()["detail"].lower()
    assert "sqlalchemy" not in response.json()["detail"].lower()
    assert "postgres" not in response.json()["detail"].lower()


async def test_skill_upload_duplicate_contract(skills_api) -> None:
    client, _ = skills_api
    source = b"---\nname: Reviewer\n---\nUse supplied evidence.\n"

    first = upload(client, "reviewer.md", source)
    assert first.status_code == 200
    assert upload(client, "reviewer.md", source).status_code == 409
    assert upload(client, "renamed.md", source).status_code == 409

    changed_name = upload(
        client, "reviewer.md", b"---\nname: Alternate\n---\nUse supplied evidence.\n"
    )
    changed_body = upload(
        client, "reviewer.md", b"---\nname: Reviewer\n---\nUse different evidence.\n"
    )
    assert changed_name.status_code == changed_body.status_code == 200
    assert len(client.get("/api/skills").json()) == 3


async def test_skill_crud_does_not_touch_knowledge_or_embedding_services(
    skills_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, session_factory = skills_api
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    async with session_factory() as session:
        document = Document(
            id=document_id,
            filename="architecture.md",
            media_type="text/markdown",
            size_bytes=32,
            sha256="a" * 64,
            status="ready",
        )
        chunk = DocumentChunk(
            id=chunk_id,
            document_id=document_id,
            chunk_index=0,
            text="Python owns business logic.",
            embedding=[0.0] * 384,
            page_number=None,
            section="Architecture",
            metadata_={},
        )
        session.add_all([document, chunk])
        await session.commit()

    async def unexpectedly_called(*args, **kwargs):
        raise AssertionError("Knowledge or embedding infrastructure must not be called for Skills.")

    monkeypatch.setattr(main.embedding_service, "embed", unexpectedly_called)
    monkeypatch.setattr(main.retrieval_service, "search", unexpectedly_called)
    monkeypatch.setattr(main.knowledge_service, "ingest", unexpectedly_called)

    before = await knowledge_state(session_factory)
    response = upload(client, "review.md", b"Use the supplied constraints.")
    assert response.status_code == 200
    assert await knowledge_state(session_factory) == before

    assert client.delete(f"/api/skills/{response.json()['id']}").status_code == 204
    assert await knowledge_state(session_factory) == before

    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Skill)) == 0


async def knowledge_state(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[int, int, uuid.UUID, uuid.UUID, list[float]]:
    async with session_factory() as session:
        document_count = await session.scalar(select(func.count()).select_from(Document))
        chunk_count = await session.scalar(select(func.count()).select_from(DocumentChunk))
        document = await session.get(Document, (await session.scalars(select(Document.id))).one())
        chunk = await session.get(
            DocumentChunk, (await session.scalars(select(DocumentChunk.id))).one()
        )
        assert document is not None
        assert chunk is not None
        return document_count, chunk_count, document.id, chunk.id, chunk.embedding


async def test_deleted_skill_remains_available_to_its_running_meeting_snapshot(skills_api) -> None:
    from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
    from meeting_copilot_backend.skills import resolve_skills
    from meeting_copilot_backend.suggestions import (
        Suggestion,
        SuggestionConfig,
        SuggestionRequest,
        SuggestionResponse,
    )

    client, session_factory = skills_api
    uploaded = upload(
        client,
        "architecture-review.md",
        b"---\nname: Architecture review\nversion: 1\n---\nKeep business logic in Python.",
    )
    assert uploaded.status_code == 200
    skill_id = uploaded.json()["id"]

    async def resolver(ids: list[str]):
        async with session_factory() as session:
            return await resolve_skills(ids, session)

    events: list[dict[str, object]] = []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    class CaptureGenerator:
        def __init__(self) -> None:
            self.requests: list[SuggestionRequest] = []

        async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
            self.requests.append(request)
            return SuggestionResponse(
                suggestions=[Suggestion(kind="question", text="What should we decide next?")]
            )

    registry = MeetingSessionRegistry(object())
    session_id = str(uuid.uuid4())
    connection = object()
    await registry.activate_with_skills(
        session_id,
        "microphone",
        connection,
        emit,
        [skill_id],
        resolver,
    )
    state = registry._sessions[session_id]
    snapshot = state.active_skills

    assert client.delete(f"/api/skills/{skill_id}").status_code == 204
    assert state.active_skills == snapshot
    assert state.active_skills[0].instructions == "Keep business logic in Python."

    generator = CaptureGenerator()
    state.suggestions._generator = generator
    state.suggestions._config = SuggestionConfig(debounce_seconds=0)
    registry.add_utterance(
        session_id, "microphone", "We should decide the next implementation step."
    )
    state.suggestions.context_updated([])
    assert state.suggestions._task is not None
    await state.suggestions._task
    assert generator.requests[0].active_skills == snapshot

    new_registry = MeetingSessionRegistry(object())
    with pytest.raises(ValueError, match="no longer exist"):
        await new_registry.activate_with_skills(
            str(uuid.uuid4()),
            "system",
            object(),
            emit,
            [skill_id],
            resolver,
        )

    await registry.deactivate(session_id, "microphone", connection)
