"""Bulk deletion safety checks that never open a database or load a model."""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from meeting_copilot_backend import main
from meeting_copilot_backend.knowledge_deletion import (
    DocumentCountChanged,
    KnowledgeDeletionService,
    StoredOriginalCleanupError,
)

pytestmark = pytest.mark.anyio
TOKEN = "private-test-token-123456"


def anyio_backend() -> str:
    return "asyncio"


class NoopCoordinator:
    @asynccontextmanager
    async def lock(self):
        yield


class FakeDeletion:
    def __init__(self) -> None:
        self.calls = 0

    async def delete_all(self, _session, expected_count: int) -> int:
        self.calls += 1
        if expected_count != 2:
            raise DocumentCountChanged(expected_count, 2)
        return 2


async def test_api_requires_configured_token_authorization_and_exact_confirmation(
    monkeypatch,
) -> None:
    deletion = FakeDeletion()
    monkeypatch.setattr(main, "knowledge_mutations", NoopCoordinator())
    monkeypatch.setattr(main, "knowledge_deletion", deletion)

    async def fake_session():
        yield object()

    main.app.dependency_overrides[main.get_session] = fake_session
    try:
        async with AsyncClient(
            transport=ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            payload = {"confirmation": "DELETE ALL", "expected_count": 2}
            monkeypatch.delenv("KB_DELETE_ALL_TOKEN", raising=False)
            response = await client.post(
                "/api/knowledge/documents/delete-all",
                json=payload,
                headers={"authorization": f"Bearer {TOKEN}"},
            )
            assert response.status_code == 503
            monkeypatch.setenv("KB_DELETE_ALL_TOKEN", "short")
            assert (
                await client.post(
                    "/api/knowledge/documents/delete-all",
                    json=payload,
                    headers={"authorization": "Bearer short"},
                )
            ).status_code == 503
            monkeypatch.setenv("KB_DELETE_ALL_TOKEN", TOKEN)
            assert (
                await client.post(
                    "/api/knowledge/documents/delete-all",
                    json=payload,
                )
            ).status_code == 401
            assert (
                await client.post(
                    "/api/knowledge/documents/delete-all",
                    json=payload,
                    headers={"authorization": "Bearer incorrect-token"},
                )
            ).status_code == 401
            assert (
                await client.post(
                    "/api/knowledge/documents/delete-all",
                    json={"confirmation": "yes", "expected_count": 2},
                    headers={"authorization": f"Bearer {TOKEN}"},
                )
            ).status_code == 422
            stale = await client.post(
                "/api/knowledge/documents/delete-all",
                json={"confirmation": "DELETE ALL", "expected_count": 1},
                headers={"authorization": f"Bearer {TOKEN}"},
            )
            assert stale.status_code == 409
            success = await client.post(
                "/api/knowledge/documents/delete-all",
                json=payload,
                headers={"authorization": f"Bearer {TOKEN}"},
            )
            assert success.status_code == 200
            assert success.json() == {"deleted": 2}
            assert deletion.calls == 2
    finally:
        main.app.dependency_overrides.pop(main.get_session, None)


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class FakeSession:
    def __init__(self, rows):
        self.rows = rows

    @asynccontextmanager
    async def begin(self):
        yield

    async def execute(self, _statement):
        return FakeResult(self.rows)


async def test_empty_and_count_mismatch_leave_files_untouched(tmp_path: Path) -> None:
    service = KnowledgeDeletionService(tmp_path)
    assert await service.delete_all(FakeSession([]), 0) == 0
    with pytest.raises(DocumentCountChanged, match="Refresh the list"):
        await service.delete_all(FakeSession([(uuid4(), "one.txt")]), 0)


async def test_stored_original_cleanup_failure_is_reported_without_content(
    tmp_path: Path,
) -> None:
    document_id = uuid4()
    (tmp_path / f"{document_id}.txt").mkdir()
    service = KnowledgeDeletionService(tmp_path)
    with pytest.raises(StoredOriginalCleanupError, match="could not remove 1") as error:
        await service.delete_all(FakeSession([(document_id, "private.txt")]), 1)
    assert "private.txt" not in str(error.value)
