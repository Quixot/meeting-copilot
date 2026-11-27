"""Bulk deletion against an explicit, initially empty disposable *_test database."""

import asyncio
import hashlib
from pathlib import Path
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select

from meeting_copilot_backend import main
from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_deletion import (
    KnowledgeDeletionService,
    KnowledgeMutationCoordinator,
)
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk, Skill
from meeting_copilot_backend.knowledge_service import DocumentIngestionService
from meeting_copilot_backend.retrieval import RetrievalService

pytestmark = pytest.mark.anyio
TOKEN = "disposable-test-token-123456"


def anyio_backend() -> str:
    return "asyncio"


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]


async def test_delete_all_cascades_retrieval_reimport_and_serializes_ingestion(
    destructive_test_database, tmp_path: Path, monkeypatch
) -> None:
    test_sessions, test_engine = destructive_test_database
    async with test_sessions() as session:
        existing_documents = await session.scalar(select(func.count()).select_from(Document))
        existing_chunks = await session.scalar(select(func.count()).select_from(DocumentChunk))
    if existing_documents or existing_chunks:
        pytest.skip("Bulk deletion integration requires an empty disposable *_test KB.")

    marker = str(uuid4())
    payloads = [
        f"First indexed {marker}".encode(),
        f"Second indexed {marker}".encode(),
        f"Concurrent indexed {marker}".encode(),
        f"New indexed {marker}".encode(),
    ]
    hashes = [hashlib.sha256(payload).hexdigest() for payload in payloads]
    skill_id = uuid4()
    storage = tmp_path / "uploads"
    embeddings = EmbeddingService(FakeEmbedder())
    service = DocumentIngestionService(embeddings, KnowledgeConfig(storage_dir=storage))
    coordinator = KnowledgeMutationCoordinator(test_engine)
    monkeypatch.setattr(main, "knowledge_service", service)
    monkeypatch.setattr(main, "knowledge_mutations", coordinator)
    monkeypatch.setattr(main, "knowledge_deletion", KnowledgeDeletionService(storage))
    monkeypatch.setattr(main, "retrieval_service", RetrievalService(embeddings))
    monkeypatch.setenv("KB_DELETE_ALL_TOKEN", TOKEN)

    async def session_override():
        async with test_sessions() as session:
            yield session

    main.app.dependency_overrides[main.get_session] = session_override
    auth = {"authorization": f"Bearer {TOKEN}"}
    created_ids = []
    try:
        async with test_sessions() as session:
            session.add(
                Skill(
                    id=skill_id,
                    name="Unrelated skill",
                    description=None,
                    instructions="Keep this record.",
                    version=None,
                    source_filename="skill.md",
                    content_sha256=hashlib.sha256(marker.encode()).hexdigest(),
                )
            )
            await session.commit()

        async with AsyncClient(
            transport=ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            for index, payload in enumerate(payloads[:2], 1):
                response = await client.post(
                    "/api/knowledge/documents",
                    files={"file": (f"document-{index}.txt", payload, "text/plain")},
                )
                assert response.status_code == 200, response.text
                created_ids.append(response.json()["id"])
            async with test_sessions() as session:
                assert await session.scalar(select(func.count()).select_from(Document)) == 2
                assert await session.scalar(select(func.count()).select_from(DocumentChunk)) == 2
            assert all((storage / f"{document_id}.txt").exists() for document_id in created_ids)

            entered, release = asyncio.Event(), asyncio.Event()

            async def delayed_ingest():
                async with coordinator.lock():
                    entered.set()
                    await release.wait()
                    async with test_sessions() as session:
                        return await service.ingest(
                            "concurrent.txt", "text/plain", payloads[2], session
                        )

            ingest_task = asyncio.create_task(delayed_ingest())
            await asyncio.wait_for(entered.wait(), timeout=3)
            delete_task = asyncio.create_task(
                client.post(
                    "/api/knowledge/documents/delete-all",
                    json={"confirmation": "DELETE ALL", "expected_count": 2},
                    headers=auth,
                )
            )
            await asyncio.sleep(0.05)
            assert not delete_task.done()
            release.set()
            third = await ingest_task
            created_ids.append(str(third.id))
            stale = await delete_task
            assert stale.status_code == 409
            async with test_sessions() as session:
                assert await session.scalar(select(func.count()).select_from(Document)) == 3

            deleted = await client.post(
                "/api/knowledge/documents/delete-all",
                json={"confirmation": "DELETE ALL", "expected_count": 3},
                headers=auth,
            )
            assert deleted.status_code == 200, deleted.text
            assert deleted.json() == {"deleted": 3}
            assert all(not (storage / f"{document_id}.txt").exists() for document_id in created_ids)
            async with test_sessions() as session:
                assert await session.scalar(select(func.count()).select_from(Document)) == 0
                assert await session.scalar(select(func.count()).select_from(DocumentChunk)) == 0
                assert await session.get(Skill, skill_id) is not None
            assert (await client.get("/api/knowledge/documents")).json() == []
            search = await client.post("/api/knowledge/search", json={"query": marker, "limit": 5})
            assert search.status_code == 200 and search.json() == []

            empty = await client.post(
                "/api/knowledge/documents/delete-all",
                json={"confirmation": "DELETE ALL", "expected_count": 0},
                headers=auth,
            )
            assert empty.status_code == 200 and empty.json() == {"deleted": 0}
            imported = await client.post(
                "/api/knowledge/documents",
                files={"file": ("new.txt", payloads[3], "text/plain")},
            )
            assert imported.status_code == 200, imported.text
            search = await client.post("/api/knowledge/search", json={"query": marker, "limit": 5})
            assert search.status_code == 200
            assert {item["document_id"] for item in search.json()} == {imported.json()["id"]}
    finally:
        main.app.dependency_overrides.pop(main.get_session, None)
        async with test_sessions() as session, session.begin():
            await session.execute(delete(Document).where(Document.sha256.in_(hashes)))
            await session.execute(delete(Skill).where(Skill.id == skill_id))
