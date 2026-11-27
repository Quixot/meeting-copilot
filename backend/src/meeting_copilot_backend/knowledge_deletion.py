"""Serialized Knowledge Base mutations and scoped bulk document deletion."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from meeting_copilot_backend.knowledge_models import Document

# One application-wide advisory key, scoped by PostgreSQL to the connected database.
_KB_MUTATION_LOCK = 0x4B424D5554415445


class KnowledgeMutationCoordinator:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    @asynccontextmanager
    async def lock(self) -> AsyncIterator[None]:
        # A separate connection keeps the lock across ingestion's own commits/rollbacks.
        # Transaction end releases it even if the request is cancelled.
        async with self._engine.begin() as connection:
            await connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"), {"key": _KB_MUTATION_LOCK}
            )
            yield


class StoredOriginalCleanupError(RuntimeError):
    def __init__(self, deleted: int, failed: int) -> None:
        super().__init__(
            f"Deleted {deleted} database documents, but could not remove "
            f"{failed} stored original files. Check Knowledge Base storage permissions."
        )
        self.deleted = deleted
        self.failed = failed


class DocumentCountChanged(ValueError):
    def __init__(self, expected: int, actual: int) -> None:
        super().__init__(
            f"Knowledge Base changed: expected {expected} documents, found {actual}. "
            "Refresh the list and confirm again."
        )


class KnowledgeDeletionService:
    def __init__(self, storage_dir: Path) -> None:
        self._storage_dir = storage_dir

    async def delete_all(self, session: AsyncSession, expected_count: int) -> int:
        # The FK cascade removes chunks and their vector embeddings in this transaction.
        async with session.begin():
            deleted = (
                await session.execute(delete(Document).returning(Document.id, Document.filename))
            ).all()
            if len(deleted) != expected_count:
                raise DocumentCountChanged(expected_count, len(deleted))

        failed_files = 0
        for document_id, filename in deleted:
            # Ingestion writes only UUID-named originals under this configured directory.
            original = self._storage_dir / f"{document_id}{Path(filename).suffix.lower()}"
            try:
                original.unlink(missing_ok=True)
            except OSError:
                failed_files += 1
        if failed_files:
            raise StoredOriginalCleanupError(len(deleted), failed_files)
        return len(deleted)
