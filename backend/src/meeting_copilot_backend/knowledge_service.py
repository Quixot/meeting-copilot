import hashlib
import io
import uuid
from pathlib import Path
from typing import Mapping

import pymupdf
from docx import Document as Docx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from meeting_copilot_backend.chunking import ExtractedUnit, chunk_units
from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk
from meeting_copilot_backend.vector_space import (
    VectorSpaceMismatch,
    ensure_vector_space,
    vector_metadata,
)


class DuplicateDocumentError(ValueError):
    pass


class DocumentIngestionService:
    def __init__(
        self,
        embeddings: EmbeddingService,
        config: KnowledgeConfig = KnowledgeConfig(),
    ) -> None:
        self.embeddings = embeddings
        self.config = config

    async def ingest(
        self,
        filename: str,
        media_type: str,
        data: bytes,
        session: AsyncSession,
        *,
        source_metadata: Mapping[str, str] | None = None,
    ) -> Document:
        if len(data) > self.config.max_upload_bytes:
            raise ValueError("Document exceeds the 20 MB upload limit.")
        digest = hashlib.sha256(data).hexdigest()
        existing = await session.scalar(select(Document).where(Document.sha256 == digest))
        if existing:
            raise DuplicateDocumentError("An identical document is already indexed.")
        await session.rollback()

        safe_name = (
            source_metadata["archive_path"]
            if source_metadata and "archive_path" in source_metadata
            else Path(filename).name
        )
        if len(safe_name) > 255:
            raise ValueError("Document source path exceeds 255 characters.")
        suffix = Path(filename).suffix.lower()
        document = Document(
            id=uuid.uuid4(),
            filename=safe_name,
            media_type=media_type,
            size_bytes=len(data),
            sha256=digest,
        )
        stored_path = self.config.storage_dir / f"{document.id}{suffix}"
        try:
            units = self._extract(safe_name, data)
            chunks = chunk_units(units)
            if not chunks:
                raise ValueError("No extractable text was found in this document.")
            vectors = await self.embeddings.embed_documents([chunk.text for chunk in chunks])
            async with session.begin():
                await ensure_vector_space(session, self.embeddings.profile, writing=True)
                session.add(document)
                self.config.storage_dir.mkdir(parents=True, exist_ok=True)
                stored_path.write_bytes(data)
                database_chunks = [
                    DocumentChunk(
                        document_id=document.id,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        embedding=vector,
                        page_number=chunk.page_number,
                        section=chunk.section,
                        metadata_={
                            "filename": safe_name,
                            **vector_metadata(self.embeddings.profile),
                            **(source_metadata or {}),
                        },
                    )
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
                session.add_all(database_chunks)
                document.status = "ready"
            await session.refresh(document)
            return document
        except VectorSpaceMismatch:
            self._remove_stored_original(stored_path)
            raise
        except IntegrityError as error:
            self._remove_stored_original(stored_path)
            raise DuplicateDocumentError("An identical document is already indexed.") from error
        except Exception as error:
            self._remove_stored_original(stored_path)
            await session.rollback()
            failed = Document(
                filename=safe_name,
                media_type=media_type,
                size_bytes=len(data),
                sha256=digest,
                status="failed",
                error_message=str(error)[:500],
            )
            session.add(failed)
            try:
                await session.commit()
                await session.refresh(failed)
            except IntegrityError:
                await session.rollback()
                raise DuplicateDocumentError("An identical document is already indexed.") from error
            return failed

    def _remove_stored_original(self, stored_path: Path) -> None:
        try:
            if stored_path.exists():
                stored_path.unlink()
        except OSError:
            pass

    def _extract(self, filename: str, data: bytes) -> list[ExtractedUnit]:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            pdf = pymupdf.open(stream=data, filetype="pdf")
            return [
                ExtractedUnit(page.get_text(), page_number=index + 1)
                for index, page in enumerate(pdf)
            ]
        if suffix == ".docx":
            document = Docx(io.BytesIO(data))
            section: str | None = None
            units: list[ExtractedUnit] = []
            for paragraph in document.paragraphs:
                if paragraph.style.name.startswith("Heading"):
                    section = paragraph.text
                elif paragraph.text.strip():
                    units.append(ExtractedUnit(paragraph.text, section=section))
            return units
        if suffix == ".txt":
            return [ExtractedUnit(data.decode("utf-8"))]
        if suffix == ".md":
            return self._extract_markdown(data.decode("utf-8"))
        raise ValueError("Supported file types are PDF, DOCX, TXT, and Markdown.")

    def _extract_markdown(self, content: str) -> list[ExtractedUnit]:
        units: list[ExtractedUnit] = []
        section: str | None = None
        paragraphs: list[str] = []
        for line in content.splitlines():
            if line.startswith("#") and line.lstrip("#").startswith(" "):
                if paragraphs:
                    units.append(ExtractedUnit("\n".join(paragraphs), section=section))
                    paragraphs = []
                section = line.lstrip("#").strip()
            elif line.strip():
                paragraphs.append(line)
            elif paragraphs:
                units.append(ExtractedUnit("\n".join(paragraphs), section=section))
                paragraphs = []
        if paragraphs:
            units.append(ExtractedUnit("\n".join(paragraphs), section=section))
        return units
