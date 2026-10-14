"""Fake model tests; database cases require an explicitly named isolated *_test DB."""

import asyncio
import os
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from meeting_copilot_backend.embedding_profiles import BGE_PROFILE, E5_PROFILE, profile_from_config
from meeting_copilot_backend.embeddings import EmbeddingService, SentenceTransformerEmbedder
from meeting_copilot_backend.kb_reembed import main, reembed_chunks
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk
from meeting_copilot_backend.knowledge_service import DocumentIngestionService
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.vector_space import VectorSpaceMismatch, vector_metadata


class FakeEmbedder:
    def __init__(self, fail_call: int | None = None, dimensions: int = 384) -> None:
        self.calls: list[list[str]] = []
        self.fail_call = fail_call
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if len(self.calls) == self.fail_call:
            raise RuntimeError("deliberate embedding failure")
        return [[0.0, 1.0] + [0.0] * (self.dimensions - 2) for _ in texts]


@pytest.mark.anyio
async def test_e5_query_and_passage_formatting_and_dimension_validation() -> None:
    fake = FakeEmbedder()
    service = EmbeddingService(fake, E5_PROFILE)
    texts = ["Docker Compose", "PostgreSQL"]
    await service.embed_documents(texts)
    await service.embed_queries(["Где хранятся данные?"])
    assert texts == ["Docker Compose", "PostgreSQL"]
    assert fake.calls == [
        ["passage: Docker Compose", "passage: PostgreSQL"],
        ["query: Где хранятся данные?"],
    ]
    with pytest.raises(ValueError, match="384"):
        await EmbeddingService(FakeEmbedder(dimensions=3), E5_PROFILE).embed_documents(["x"])


def test_default_policy_is_e5_and_vector_identity_excludes_local_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    config = KnowledgeConfig()
    assert config.embedding_model == E5_PROFILE.model_id
    assert profile_from_config(config).space_id == E5_PROFILE.space_id
    assert (
        profile_from_config(KnowledgeConfig(embedding_model_path=tmp_path)).space_id
        == E5_PROFILE.space_id
    )
    assert BGE_PROFILE.space_id != E5_PROFILE.space_id
    with pytest.raises(ValueError, match="Unsupported"):
        profile_from_config(KnowledgeConfig(embedding_model="unknown"))
    with pytest.raises(ValueError, match="dimensions"):
        profile_from_config(KnowledgeConfig(embedding_dimensions=1024))


def test_reembedding_cli_requires_confirmation_without_running_models() -> None:
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--confirm", "--batch-size", "0"])


def test_mismatched_adapter_profile_cannot_be_overridden() -> None:
    adapter = SentenceTransformerEmbedder(KnowledgeConfig(embedding_model=BGE_PROFILE.model_id))
    with pytest.raises(ValueError, match="same space"):
        EmbeddingService(adapter, E5_PROFILE)


@pytest.mark.anyio
async def test_startup_never_runs_reembedding(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from fastapi import FastAPI

    from meeting_copilot_backend import kb_reembed
    from meeting_copilot_backend import main as application

    async def forbidden(*args, **kwargs):
        pytest.fail("Startup must never re-embed KB data.")

    monkeypatch.setattr(kb_reembed, "reembed_chunks", forbidden)
    monkeypatch.setattr(
        application,
        "knowledge_config",
        replace(KnowledgeConfig(), embedding_warmup_on_startup=False),
    )
    monkeypatch.setattr(application, "transcription_warmup_on_startup", False)
    async with application.lifespan(FastAPI()):
        pass


@pytest.fixture
async def database():
    url = os.getenv("KB_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set KB_TEST_DATABASE_URL to a migrated PostgreSQL *_test database.")
    if not (make_url(url).database or "").endswith("_test"):
        pytest.fail("Refusing destructive fixture on a non-_test database.")
    engine = create_async_engine(url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def clear() -> None:
        async with engine.begin() as connection:
            await connection.execute(text("TRUNCATE document_chunks, documents CASCADE"))

    await clear()
    try:
        yield sessions, engine
    finally:
        await clear()
        await engine.dispose()


async def seed(sessions, *, tagged: bool = True) -> tuple[UUID, list[UUID]]:
    document_id = UUID(int=1)
    ids = [UUID(int=2), UUID(int=3)]
    async with sessions.begin() as session:
        session.add(
            Document(
                id=document_id,
                filename="legacy.txt",
                media_type="text/plain",
                size_bytes=123,
                sha256="a" * 64,
                status="ready",
            )
        )
        await session.flush()
        session.add_all(
            [
                DocumentChunk(
                    id=chunk_id,
                    document_id=document_id,
                    chunk_index=index,
                    text=f"Original chunk {index}",
                    embedding=[1.0] + [0.0] * 383,
                    metadata_={
                        "filename": "legacy.txt",
                        **(vector_metadata(BGE_PROFILE) if tagged else {}),
                    },
                )
                for index, chunk_id in enumerate(ids)
            ]
        )
    return document_id, ids


async def snapshot(sessions) -> list[tuple]:
    async with sessions() as session:
        rows = (
            await session.execute(
                select(
                    Document.id,
                    Document.filename,
                    Document.sha256,
                    Document.status,
                    DocumentChunk.id,
                    DocumentChunk.text,
                    DocumentChunk.embedding,
                    DocumentChunk.metadata_,
                )
                .join(DocumentChunk)
                .order_by(DocumentChunk.chunk_index)
            )
        ).all()
        return [
            tuple(value.tolist() if hasattr(value, "tolist") else value for value in row)
            for row in rows
        ]


@pytest.mark.anyio
@pytest.mark.parametrize("tagged", [False, True])
async def test_atomic_reembedding_preserves_identity_text_hashes_and_unrelated_metadata(
    database, tagged: bool
) -> None:
    sessions, _ = database
    document_id, ids = await seed(sessions, tagged=tagged)
    before = await snapshot(sessions)
    fake = FakeEmbedder()
    messages = []
    async with sessions() as session:
        report = await reembed_chunks(
            session, EmbeddingService(fake, E5_PROFILE), batch_size=1, progress=messages.append
        )
    after = await snapshot(sessions)
    assert report == {"documents": 1, "chunks": 2, "model": E5_PROFILE.model_id, "dimensions": 384}
    assert [row[:6] for row in before] == [row[:6] for row in after]
    assert after[0][0] == document_id
    assert [row[4] for row in after] == ids
    assert all(row[6] == [0.0, 1.0] + [0.0] * 382 for row in after)
    assert all(row[7]["embedding_space"] == E5_PROFILE.space_id for row in after)
    assert all(row[7]["filename"] == "legacy.txt" for row in after)
    assert fake.calls == [["passage: Original chunk 0"], ["passage: Original chunk 1"]]
    assert "2/2" in messages[-2]
    assert "atomically" in messages[-1]


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["embedding", "dimensions", "database"])
async def test_failure_preserves_all_previous_vectors_and_tags_and_session_is_usable(
    database, failure: str
) -> None:
    sessions, engine = database
    await seed(sessions)
    before = await snapshot(sessions)
    fake = FakeEmbedder(
        fail_call=2 if failure == "embedding" else None,
        dimensions=3 if failure == "dimensions" else 384,
    )

    def fail_after_update(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().startswith("UPDATE document_chunks"):
            raise RuntimeError("deliberate database failure after UPDATE")

    if failure == "database":
        event.listen(engine.sync_engine, "after_cursor_execute", fail_after_update)
    try:
        async with sessions() as session:
            with pytest.raises((RuntimeError, ValueError)):
                await reembed_chunks(
                    session,
                    EmbeddingService(fake, E5_PROFILE),
                    batch_size=1,
                    progress=lambda _: None,
                )
            assert await session.scalar(text("SELECT 1")) == 1
    finally:
        if failure == "database":
            event.remove(engine.sync_engine, "after_cursor_execute", fail_after_update)
    assert await snapshot(sessions) == before


@pytest.mark.anyio
@pytest.mark.parametrize("tagged", [False, True])
async def test_mismatch_fails_before_query_embedding_and_after_reembed_search_works(
    database, tagged: bool
) -> None:
    sessions, _ = database
    await seed(sessions, tagged=tagged)
    fake = FakeEmbedder()
    service = EmbeddingService(fake, E5_PROFILE)
    async with sessions() as session:
        with pytest.raises(VectorSpaceMismatch, match="reembed"):
            await RetrievalService(service).search("Russian query", 3, session)
    assert fake.calls == []
    async with sessions() as session:
        await reembed_chunks(session, service, progress=lambda _: None)
    async with sessions() as session:
        found = await RetrievalService(service).search("Где хранятся данные?", 3, session)
    assert fake.calls[-1] == ["query: Где хранятся данные?"]
    assert len(found) == 2
    assert all(item.similarity == pytest.approx(1) for item in found)
    async with sessions() as session:
        with pytest.raises(VectorSpaceMismatch):
            await RetrievalService(EmbeddingService(FakeEmbedder(), BGE_PROFILE)).search(
                "x", 3, session
            )


@pytest.mark.anyio
async def test_ingestion_prefix_only_reaches_model_not_stored_text(
    database, tmp_path: Path
) -> None:
    sessions, _ = database
    fake = FakeEmbedder()
    service = DocumentIngestionService(
        EmbeddingService(fake, E5_PROFILE), KnowledgeConfig(storage_dir=tmp_path)
    )
    async with sessions() as session:
        document = await service.ingest("new.txt", "text/plain", b"Unprefixed original", session)
    assert document.status == "ready"
    assert fake.calls == [["passage: Unprefixed original"]]
    async with sessions() as session:
        chunk = await session.scalar(select(DocumentChunk))
        assert chunk.text == "Unprefixed original"
        assert chunk.metadata_["embedding_space"] == E5_PROFILE.space_id


@pytest.mark.anyio
async def test_ingestion_cannot_mix_new_vectors_with_legacy_corpus(
    database, tmp_path: Path
) -> None:
    sessions, _ = database
    await seed(sessions)
    before = await snapshot(sessions)
    service = DocumentIngestionService(
        EmbeddingService(FakeEmbedder(), E5_PROFILE), KnowledgeConfig(storage_dir=tmp_path)
    )
    async with sessions() as session:
        with pytest.raises(VectorSpaceMismatch):
            await service.ingest("new.txt", "text/plain", b"New text", session)
    assert await snapshot(sessions) == before
    assert list(tmp_path.iterdir()) == []


@pytest.mark.anyio
async def test_cancelled_reembedding_rolls_back_and_releases_lock(database) -> None:
    sessions, _ = database
    await seed(sessions)
    before = await snapshot(sessions)
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingService(EmbeddingService):
        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            entered.set()
            await release.wait()
            return await super().embed_documents(texts)

    async with sessions() as session:
        task = asyncio.create_task(
            reembed_chunks(
                session, BlockingService(FakeEmbedder(), E5_PROFILE), progress=lambda _: None
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await session.scalar(text("SELECT 1")) == 1
    assert await snapshot(sessions) == before


@pytest.mark.anyio
async def test_http_search_mismatch_returns_actionable_error_without_model_work() -> None:
    from httpx import ASGITransport, AsyncClient

    from meeting_copilot_backend import main as application

    class UnknownVectors:
        async def scalar(self, statement):
            return UUID(int=1)

    async def session_override():
        yield UnknownVectors()

    application.app.dependency_overrides[application.get_session] = session_override
    try:
        async with AsyncClient(
            transport=ASGITransport(app=application.app), base_url="http://test"
        ) as client:
            response = await client.post("/api/knowledge/search", json={"query": "x", "limit": 3})
        assert response.status_code == 409
        assert "meeting-copilot-kb-reembed" in response.json()["detail"]
    finally:
        application.app.dependency_overrides.pop(application.get_session, None)
