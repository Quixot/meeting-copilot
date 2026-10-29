"""Bounded, sequential ZIP transport for ordinary Knowledge Base ingestion."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import zipfile
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal, Protocol
from uuid import UUID

from fastapi import UploadFile
from pydantic import BaseModel

from meeting_copilot_backend.knowledge_service import DuplicateDocumentError

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".pdf", ".docx"})
MB = 1024 * 1024


class ImportedDocument(Protocol):
    id: UUID
    status: str
    error_message: str | None


IngestEntry = Callable[[str, bytes, Mapping[str, str]], Awaitable[ImportedDocument]]
EntryStatus = Literal["imported", "skipped", "duplicate", "failed"]


class ZipEntryResult(BaseModel):
    path: str
    status: EntryStatus
    document_id: UUID | None = None
    error: str | None = None


class ZipImportResult(BaseModel):
    archive_name: str
    total_entries: int
    supported_entries: int
    imported: int
    skipped: int
    duplicates: int
    failed: int
    entries: list[ZipEntryResult]


class ZipImportError(ValueError):
    def __init__(self, message: str, status_code: int = 400, *, abort: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.abort = abort


@dataclass(frozen=True)
class ZipImportConfig:
    max_zip_bytes: int = 200 * MB
    max_entries: int = 10_000
    max_entry_bytes: int = 20 * MB
    max_total_bytes: int = 500 * MB
    max_compression_ratio: int = 200

    def __post_init__(self) -> None:
        if (
            min(
                self.max_zip_bytes,
                self.max_entries,
                self.max_entry_bytes,
                self.max_total_bytes,
                self.max_compression_ratio,
            )
            < 1
        ):
            raise ValueError("ZIP import limits must be positive.")

    @classmethod
    def from_environment(cls) -> ZipImportConfig:
        return cls(
            max_zip_bytes=int(os.getenv("KB_ZIP_MAX_UPLOAD_BYTES", str(200 * MB))),
            max_entries=int(os.getenv("KB_ZIP_MAX_ENTRIES", "10000")),
            max_entry_bytes=int(os.getenv("KB_ZIP_MAX_ENTRY_BYTES", str(20 * MB))),
            max_total_bytes=int(os.getenv("KB_ZIP_MAX_TOTAL_BYTES", str(500 * MB))),
            max_compression_ratio=int(os.getenv("KB_ZIP_MAX_COMPRESSION_RATIO", "200")),
        )


async def spool_upload(file: UploadFile, max_bytes: int) -> BinaryIO:
    """Copy an UploadFile in bounded blocks, spilling larger archives to a temp file."""
    target = tempfile.SpooledTemporaryFile(max_size=8 * MB, mode="w+b")
    total = 0
    try:
        while block := await file.read(MB):
            total += len(block)
            if total > max_bytes:
                raise ZipImportError("ZIP archive exceeds the upload-size limit.", 413)
            target.write(block)
        target.seek(0)
        return target
    except Exception:
        target.close()
        raise


def _entry_path(info: zipfile.ZipInfo) -> tuple[str | None, str | None]:
    raw = info.filename
    normalized = raw.replace("\\", "/")
    if not normalized or any(ord(char) < 32 for char in normalized):
        return None, "Invalid archive path."
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        return None, "Absolute archive path is not allowed."
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None, "Archive path traversal is not allowed."
    if len(normalized) > 255:
        return None, "Archive path exceeds 255 characters."
    if any(part.startswith(".") or part == "__MACOSX" for part in parts):
        return None, "Hidden operating-system metadata is ignored."
    if any(part.casefold() == "thumbs.db" for part in parts):
        return None, "Hidden operating-system metadata is ignored."
    if info.create_system == 3:
        file_type = stat.S_IFMT(info.external_attr >> 16)
        if file_type not in {0, stat.S_IFREG}:
            return None, "Symlink or special-file entry is not allowed."
    return normalized, None


class ZipImportService:
    def __init__(self, ingest_entry: IngestEntry, config: ZipImportConfig) -> None:
        self._ingest_entry = ingest_entry
        self.config = config

    async def import_archive(self, archive_name: str, source: BinaryIO) -> ZipImportResult:
        if Path(archive_name).suffix.casefold() != ".zip":
            raise ZipImportError("Upload a .zip archive.")
        try:
            archive = zipfile.ZipFile(source)
            infos = archive.infolist()
        except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as error:
            raise ZipImportError("Invalid ZIP archive.") from error
        with archive:
            if len(infos) > self.config.max_entries:
                raise ZipImportError("ZIP archive exceeds the entry-count limit.", 413)
            if sum(info.file_size for info in infos) > self.config.max_total_bytes:
                raise ZipImportError("ZIP archive exceeds the total uncompressed-size limit.", 413)
            entries: list[ZipEntryResult] = []
            supported = 0
            actual_total = 0
            for info in infos:
                path, path_error = _entry_path(info)
                display_path = path or info.filename
                if info.is_dir() or info.filename.endswith("\\"):
                    entries.append(
                        ZipEntryResult(
                            path=display_path, status="skipped", error="Directory entry."
                        )
                    )
                    continue
                if (
                    Path(info.filename.replace("\\", "/")).suffix.casefold()
                    not in SUPPORTED_EXTENSIONS
                ):
                    entries.append(
                        ZipEntryResult(
                            path=display_path, status="skipped", error="Unsupported file type."
                        )
                    )
                    continue
                supported += 1
                reason = path_error
                if info.flag_bits & 1:
                    reason = "Encrypted ZIP entries are not supported."
                elif info.file_size > self.config.max_entry_bytes:
                    reason = "Entry exceeds the uncompressed-size limit."
                elif info.file_size and (
                    info.compress_size == 0
                    or info.file_size > info.compress_size * self.config.max_compression_ratio
                ):
                    reason = "Entry exceeds the compression-ratio limit."
                if reason:
                    entries.append(
                        ZipEntryResult(path=display_path, status="skipped", error=reason)
                    )
                    continue
                try:
                    with archive.open(info) as entry:
                        content = entry.read(self.config.max_entry_bytes + 1)
                    actual_total += len(content)
                    if len(content) > self.config.max_entry_bytes:
                        raise ZipImportError("Entry exceeds the uncompressed-size limit.", 413)
                    if actual_total > self.config.max_total_bytes:
                        raise ZipImportError(
                            "ZIP archive exceeds the total uncompressed-size limit.",
                            413,
                            abort=True,
                        )
                    document = await self._ingest_entry(
                        path,
                        content,
                        {"archive_name": archive_name, "archive_path": path},
                    )
                    entries.append(
                        ZipEntryResult(
                            path=path,
                            status="imported" if document.status == "ready" else "failed",
                            document_id=document.id,
                            error=document.error_message if document.status != "ready" else None,
                        )
                    )
                except DuplicateDocumentError:
                    entries.append(
                        ZipEntryResult(
                            path=path,
                            status="duplicate",
                            error="Identical document already indexed.",
                        )
                    )
                except ZipImportError as error:
                    if error.abort:
                        raise
                    entries.append(ZipEntryResult(path=path, status="skipped", error=str(error)))
                except (zipfile.BadZipFile, RuntimeError, OSError, EOFError):
                    entries.append(
                        ZipEntryResult(
                            path=path, status="failed", error="ZIP entry could not be read."
                        )
                    )
                except Exception:
                    entries.append(
                        ZipEntryResult(path=path, status="failed", error="Document import failed.")
                    )
            return ZipImportResult(
                archive_name=archive_name,
                total_entries=len(infos),
                supported_entries=supported,
                imported=sum(item.status == "imported" for item in entries),
                skipped=sum(item.status == "skipped" for item in entries),
                duplicates=sum(item.status == "duplicate" for item in entries),
                failed=sum(item.status == "failed" for item in entries),
                entries=entries,
            )
