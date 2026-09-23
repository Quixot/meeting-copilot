from pathlib import Path

import pytest
from sqlalchemy import text

from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_database import engine, sessions
from meeting_copilot_backend.knowledge_models import Document
from meeting_copilot_backend.knowledge_service import (
    DocumentIngestionService,
    DuplicateDocumentError,
)

pytestmark = pytest.mark.anyio


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]


class FailingEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding unavailable")


def anyio_backend() -> str:
    return "asyncio"


async def reset_database() -> None:
    async with sessions() as session:
        await session.execute(text("TRUNCATE document_chunks, documents CASCADE"))
        await session.commit()


@pytest.fixture(autouse=True)
async def isolated_database(tmp_path: Path):
    await reset_database()
    try:
        yield tmp_path
    finally:
        await reset_database()
        await engine.dispose()


def make_service(tmp_path: Path, embedder=FakeEmbedder()) -> DocumentIngestionService:
    config = KnowledgeConfig(storage_dir=tmp_path / "uploads")
    return DocumentIngestionService(EmbeddingService(embedder), config)


async def ingest(service: DocumentIngestionService, filename: str, data: bytes):
    async with sessions() as session:
        return await service.ingest(filename, "text/plain", data, session)


async def count(table: str) -> int:
    async with sessions() as session:
        return await session.scalar(text(f"SELECT count(*) FROM {table}"))


async def test_successful_txt_ingestion_persists_chunks_and_original(
    isolated_database: Path,
) -> None:
    service = make_service(isolated_database)
    document = await ingest(service, "notes.txt", b"Navigation is the default context.")

    assert document.status == "ready"
    assert len(document.sha256) == 64
    assert await count("documents") == 1
    assert await count("document_chunks") == 1
    assert (isolated_database / "uploads" / f"{document.id}.txt").exists()


async def test_embedding_failure_persists_failed_document_without_chunks(
    isolated_database: Path,
) -> None:
    service = make_service(isolated_database, FailingEmbedder())
    document = await ingest(service, "notes.txt", b"Useful text")

    assert document.status == "failed"
    assert "embedding unavailable" in document.error_message
    assert await count("document_chunks") == 0
    assert not (isolated_database / "uploads" / f"{document.id}.txt").exists()
    assert await count("documents") == 1


async def test_duplicate_sha_is_rejected_and_only_one_document_exists(
    isolated_database: Path,
) -> None:
    service = make_service(isolated_database)
    await ingest(service, "notes.txt", b"Same text")

    with pytest.raises(DuplicateDocumentError):
        await ingest(service, "copy.txt", b"Same text")

    assert await count("documents") == 1


async def test_unsupported_and_empty_documents_are_failed(isolated_database: Path) -> None:
    service = make_service(isolated_database)
    unsupported = await ingest(service, "notes.csv", b"a,b")
    empty = await ingest(service, "empty.txt", b"   ")

    assert unsupported.status == empty.status == "failed"
    assert await count("document_chunks") == 0


async def test_deleting_document_cascades_to_chunks(isolated_database: Path) -> None:
    service = make_service(isolated_database)
    document = await ingest(service, "notes.txt", b"Deletion cascade check")
    await delete_document(document.id)

    assert await count("documents") == 0
    assert await count("document_chunks") == 0


async def delete_document(document_id) -> None:
    async with sessions() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        await session.delete(document)
        await session.commit()
