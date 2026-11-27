"""Bounded ZIP import behavior without a real embedding model or database."""

import io
import stat
import struct
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import UploadFile
from httpx import ASGITransport, AsyncClient

from meeting_copilot_backend import main
from meeting_copilot_backend.knowledge_service import DuplicateDocumentError
from meeting_copilot_backend.knowledge_zip import (
    ZipImportConfig,
    ZipImportError,
    ZipImportService,
    spool_upload,
)

pytestmark = pytest.mark.anyio


def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def no_database_mutation_lock(monkeypatch) -> None:
    class NoopCoordinator:
        @asynccontextmanager
        async def lock(self):
            yield

    monkeypatch.setattr(main, "knowledge_mutations", NoopCoordinator())


def archive(entries: list[tuple[str | zipfile.ZipInfo, bytes]]) -> io.BytesIO:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name, content in entries:
            zipped.writestr(name, content)
    data.seek(0)
    return data


class FakeIngest:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bytes, dict[str, str]]] = []
        self.seen: set[bytes] = set()

    async def __call__(self, path, content, metadata):
        self.calls.append((path, content, dict(metadata)))
        if content in self.seen:
            raise DuplicateDocumentError("An identical document is already indexed.")
        self.seen.add(content)
        if content == b"bad":
            return SimpleNamespace(
                id=uuid4(), status="failed", error_message="No extractable text."
            )
        return SimpleNamespace(id=uuid4(), status="ready", error_message=None)


def service(ingest: FakeIngest | None = None, **limits) -> tuple[ZipImportService, FakeIngest]:
    ingest = ingest or FakeIngest()
    return ZipImportService(ingest, ZipImportConfig(**limits)), ingest


async def test_two_txt_nested_paths_provenance_and_unsupported_entries() -> None:
    importer, ingest = service()
    result = await importer.import_archive(
        "python-docs.zip",
        archive(
            [
                ("a.txt", b"Alpha reference."),
                ("nested/b.TXT", b"Beta reference."),
                ("nested/", b""),
                ("ignored.bin", b"binary"),
                ("inside.zip", b"nested archive"),
                ("__MACOSX/._sidecar.md", b"hidden"),
            ]
        ),
    )
    assert (result.total_entries, result.supported_entries) == (6, 3)
    assert (result.imported, result.skipped, result.duplicates, result.failed) == (2, 4, 0, 0)
    assert [item.path for item in result.entries[:2]] == ["a.txt", "nested/b.TXT"]
    assert [call[0] for call in ingest.calls] == ["a.txt", "nested/b.TXT"]
    assert ingest.calls[1][2] == {"archive_name": "python-docs.zip", "archive_path": "nested/b.TXT"}


async def test_duplicate_and_malformed_supported_entry_leave_successes() -> None:
    importer, ingest = service()
    result = await importer.import_archive(
        "batch.zip",
        archive(
            [
                ("first.md", b"same"),
                ("second.md", b"same"),
                ("bad.txt", b"bad"),
                ("last.txt", b"last"),
            ]
        ),
    )
    assert [entry.status for entry in result.entries] == [
        "imported",
        "duplicate",
        "failed",
        "imported",
    ]
    assert (result.imported, result.duplicates, result.failed) == (2, 1, 1)
    assert len(ingest.calls) == 4
    assert result.entries[2].error == "No extractable text."


@pytest.mark.parametrize(
    "name",
    [
        "../escape.txt",
        "folder/../../escape.txt",
        "/absolute.txt",
        "C:\\drive.txt",
        "\\\\server\\share.txt",
    ],
)
async def test_unsafe_paths_never_reach_ingestion(name: str) -> None:
    importer, ingest = service()
    result = await importer.import_archive("batch.zip", archive([(name, b"secret")]))
    assert result.skipped == 1 and result.imported == 0
    assert ingest.calls == []


async def test_symlink_and_special_entries_are_skipped() -> None:
    link = zipfile.ZipInfo("link.txt")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    device = zipfile.ZipInfo("device.txt")
    device.create_system = 3
    device.external_attr = (stat.S_IFCHR | 0o600) << 16
    importer, ingest = service()
    result = await importer.import_archive(
        "batch.zip", archive([(link, b"target"), (device, b"device")])
    )
    assert result.skipped == 2 and ingest.calls == []


async def test_encrypted_flag_is_skipped_without_opening_entry() -> None:
    raw = bytearray(archive([("encrypted.txt", b"top secret")]).getvalue())
    local = raw.index(b"PK\x03\x04")
    central = raw.index(b"PK\x01\x02")
    for position in (local + 6, central + 8):
        flags = struct.unpack_from("<H", raw, position)[0]
        struct.pack_into("<H", raw, position, flags | 1)
    importer, ingest = service()
    result = await importer.import_archive("batch.zip", io.BytesIO(raw))
    assert result.skipped == 1
    assert "Encrypted" in result.entries[0].error
    assert ingest.calls == []


async def test_invalid_and_empty_archives() -> None:
    importer, _ingest = service()
    with pytest.raises(ZipImportError, match="Invalid ZIP"):
        await importer.import_archive("bad.zip", io.BytesIO(b"not a zip"))
    with pytest.raises(ZipImportError, match=".zip"):
        await importer.import_archive("bad.txt", archive([]))
    empty = await importer.import_archive("empty.zip", archive([]))
    assert empty.total_entries == empty.supported_entries == empty.imported == 0


async def test_entry_count_per_file_total_and_ratio_limits() -> None:
    importer, ingest = service(max_entries=1)
    with pytest.raises(ZipImportError, match="entry-count"):
        await importer.import_archive("two.zip", archive([("a.txt", b"a"), ("b.txt", b"b")]))
    assert ingest.calls == []
    importer, ingest = service(max_entry_bytes=3)
    result = await importer.import_archive("large.zip", archive([("a.txt", b"abcd")]))
    assert result.skipped == 1 and ingest.calls == []
    importer, ingest = service(max_total_bytes=5)
    with pytest.raises(ZipImportError, match="total uncompressed"):
        await importer.import_archive("large.zip", archive([("a.txt", b"abc"), ("b.txt", b"def")]))
    assert ingest.calls == []
    importer, ingest = service(max_compression_ratio=2)
    result = await importer.import_archive("bomb.zip", archive([("a.txt", b"x" * 5000)]))
    assert result.skipped == 1 and "compression-ratio" in result.entries[0].error
    assert ingest.calls == []


async def test_upload_stream_size_limit_and_clean_api_errors(monkeypatch) -> None:
    file = UploadFile(filename="large.zip", file=io.BytesIO(b"123456"))
    with pytest.raises(ZipImportError, match="upload-size"):
        await spool_upload(file, 5)
    importer, _ingest = service()
    monkeypatch.setattr(main, "zip_import_service", importer)
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        invalid = await client.post(
            "/api/knowledge/import-zip", files={"file": ("bad.zip", b"invalid", "application/zip")}
        )
        assert invalid.status_code == 400 and "Invalid ZIP" in invalid.json()["detail"]
        wrong = await client.post(
            "/api/knowledge/import-zip", files={"file": ("bad.txt", b"x", "text/plain")}
        )
        assert wrong.status_code == 400
        valid = await client.post(
            "/api/knowledge/import-zip",
            files={
                "file": ("docs.zip", archive([("a.txt", b"hello")]).getvalue(), "application/zip")
            },
        )
        assert valid.status_code == 200 and valid.json()["imported"] == 1


async def test_normal_document_endpoint_contract_remains_available(monkeypatch) -> None:
    class FakeService:
        async def ingest(self, filename, media_type, data, _session):
            assert (filename, data) == ("normal.txt", b"ordinary")
            return SimpleNamespace(
                id=uuid4(),
                filename=filename,
                media_type=media_type,
                size_bytes=len(data),
                status="ready",
                created_at=datetime.now(timezone.utc),
                error_message=None,
            )

    monkeypatch.setattr(main, "knowledge_service", FakeService())
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
        response = await client.post(
            "/api/knowledge/documents",
            files={"file": ("normal.txt", b"ordinary", "text/plain")},
        )
    assert response.status_code == 200
    assert response.json()["filename"] == "normal.txt"
