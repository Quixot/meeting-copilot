"""ZIP import through the real KB pipeline on an explicit disposable *_test DB."""

import hashlib
import io
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select

from meeting_copilot_backend import main
from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_deletion import KnowledgeMutationCoordinator
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk
from meeting_copilot_backend.knowledge_service import DocumentIngestionService
from meeting_copilot_backend.knowledge_zip import ZipImportConfig, ZipImportService
from meeting_copilot_backend.retrieval import RetrievalService

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 383 for _ in texts]


def make_archive(entries: list[tuple[str, bytes]]) -> bytes:
    source = io.BytesIO()
    with zipfile.ZipFile(source, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, content in entries:
            archive.writestr(path, content)
    return source.getvalue()


async def test_api_import_persists_chunks_provenance_and_partial_results(
    destructive_test_database, tmp_path: Path, monkeypatch
) -> None:
    sessions, test_engine = destructive_test_database
    monkeypatch.setattr(main, "knowledge_mutations", KnowledgeMutationCoordinator(test_engine))
    marker = str(uuid4())
    ordinary = f"Ordinary {marker}".encode()
    first = f"Asyncio reference {marker}".encode()
    second = f"Datamodel reference {marker}".encode()
    malformed = f"not a DOCX {marker}".encode()
    payloads = (ordinary, first, second, malformed)
    hashes = [hashlib.sha256(payload).hexdigest() for payload in payloads]
    embeddings = EmbeddingService(FakeEmbedder())
    service = DocumentIngestionService(
        embeddings, KnowledgeConfig(storage_dir=tmp_path / "uploads")
    )

    async def ingest_entry(path, content, metadata):
        async with sessions() as session:
            return await service.ingest(
                path, "text/plain", content, session, source_metadata=metadata
            )

    importer = ZipImportService(ingest_entry, ZipImportConfig())
    monkeypatch.setattr(main, "zip_import_service", importer)
    try:
        async with sessions() as session:
            original = await service.ingest("ordinary.txt", "text/plain", ordinary, session)
        archive_bytes = make_archive(
            [
                ("library/asyncio.txt", first),
                ("reference/datamodel.TXT", second),
                ("copy.txt", ordinary),
                ("bad.docx", malformed),
                ("ignored.bin", b"unsupported"),
            ]
        )
        async with AsyncClient(
            transport=ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/knowledge/import-zip",
                files={"file": ("python-docs.zip", archive_bytes, "application/zip")},
            )
        assert response.status_code == 200, response.text
        result = response.json()
        assert (result["total_entries"], result["supported_entries"]) == (5, 4)
        assert (result["imported"], result["duplicates"], result["skipped"], result["failed"]) == (
            2,
            1,
            1,
            1,
        )
        assert [entry["status"] for entry in result["entries"]] == [
            "imported",
            "imported",
            "duplicate",
            "failed",
            "skipped",
        ]
        async with sessions() as session:
            documents = (
                await session.scalars(select(Document).where(Document.sha256.in_(hashes)))
            ).all()
            ready = [document for document in documents if document.status == "ready"]
            assert len(documents) == 4 and len(ready) == 3
            assert original.filename == "ordinary.txt"
            assert {document.filename for document in ready} == {
                "ordinary.txt",
                "library/asyncio.txt",
                "reference/datamodel.TXT",
            }
            chunks = (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id.in_([item.id for item in ready])
                    )
                )
            ).all()
            assert len(chunks) == 3
            imported_chunks = [chunk for chunk in chunks if chunk.document_id != original.id]
            assert {chunk.metadata_["archive_path"] for chunk in imported_chunks} == {
                "library/asyncio.txt",
                "reference/datamodel.TXT",
            }
            assert all(
                chunk.metadata_["archive_name"] == "python-docs.zip" for chunk in imported_chunks
            )
            results = await RetrievalService(embeddings).search("reference", 10, session)
            assert {item.filename for item in results} >= {
                "library/asyncio.txt",
                "reference/datamodel.TXT",
            }
    finally:
        async with sessions() as session, session.begin():
            await session.execute(delete(Document).where(Document.sha256.in_(hashes)))
