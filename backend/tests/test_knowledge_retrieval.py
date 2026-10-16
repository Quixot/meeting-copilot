from pathlib import Path

import pytest
from sqlalchemy import text

from meeting_copilot_backend.embedding_profiles import BGE_PROFILE
from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_service import DocumentIngestionService
from meeting_copilot_backend.retrieval import RetrievalService

pytestmark = pytest.mark.anyio


def vector(index: int) -> list[float]:
    result = [0.0] * 384
    result[index] = 1.0
    return result


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
async def isolated_database(tmp_path: Path, destructive_test_database):
    sessions, _ = destructive_test_database
    async with sessions() as session:
        await session.execute(text("TRUNCATE document_chunks, documents CASCADE"))
        await session.commit()
    try:
        yield tmp_path
    finally:
        async with sessions() as session:
            await session.execute(text("TRUNCATE document_chunks, documents CASCADE"))
            await session.commit()


async def test_retrieval_ranks_nearest_ready_document(
    isolated_database: Path,
    destructive_test_database,
) -> None:
    sessions, _ = destructive_test_database
    query = "boundary"
    embedder = FakeEmbedder(
        {
            "Represent this sentence for searching relevant passages: boundary": vector(0),
            "nearest": vector(0),
            "farther": vector(1),
        }
    )
    service = DocumentIngestionService(
        EmbeddingService(embedder, BGE_PROFILE),
        KnowledgeConfig(storage_dir=isolated_database / "uploads"),
    )
    async with sessions() as session:
        nearest = await service.ingest("nearest.txt", "text/plain", b"nearest", session)
    async with sessions() as session:
        await service.ingest("farther.txt", "text/plain", b"farther", session)
    async with sessions() as session:
        results = await RetrievalService(EmbeddingService(embedder, BGE_PROFILE)).search(
            query, 5, session
        )

    assert [result.document_id for result in results] == [nearest.id, results[1].document_id]
    assert results[0].similarity == pytest.approx(1.0)
    assert results[1].similarity == pytest.approx(0.0)
