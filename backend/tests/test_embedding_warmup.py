import asyncio

import pytest
from fastapi import FastAPI

from meeting_copilot_backend import main
from meeting_copilot_backend.knowledge_config import KnowledgeConfig


class BlockingWarmupService:
    def __init__(self) -> None:
        self.calls = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def warmup(self) -> None:
        self.calls += 1
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class FailingWarmupService:
    async def warmup(self) -> None:
        raise RuntimeError("model unavailable")


@pytest.mark.anyio
async def test_disabled_warmup_does_not_schedule_model_loading() -> None:
    application = FastAPI()
    service = BlockingWarmupService()

    task = main.schedule_embedding_warmup(application, service, enabled=False)
    await asyncio.sleep(0)

    assert task is None
    assert service.calls == 0


@pytest.mark.anyio
async def test_enabled_warmup_is_scheduled_without_waiting_for_completion() -> None:
    application = FastAPI()
    service = BlockingWarmupService()

    task = main.schedule_embedding_warmup(application, service, enabled=True)

    assert task is application.state.embedding_warmup_task
    assert not task.done()
    await asyncio.wait_for(service.started.wait(), timeout=1)
    service.release.set()
    await task
    assert service.calls == 1


@pytest.mark.anyio
async def test_lifespan_enters_before_background_warmup_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    application = FastAPI()
    service = BlockingWarmupService()
    monkeypatch.setattr(main, "embedding_service", service)
    monkeypatch.setattr(
        main,
        "knowledge_config",
        KnowledgeConfig(embedding_warmup_on_startup=True),
    )

    async with main.lifespan(application):
        task = application.state.embedding_warmup_task
        assert not task.done()
        await asyncio.wait_for(service.started.wait(), timeout=1)
        assert not task.done()
        service.release.set()
        await task


@pytest.mark.anyio
async def test_warmup_failure_is_logged_without_crashing_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        main.logger,
        "exception",
        lambda message: messages.append(message),
    )
    application = FastAPI()

    task = main.schedule_embedding_warmup(application, FailingWarmupService(), enabled=True)

    assert task is not None
    await task
    assert messages == ["Embedding warmup failed; later Knowledge Base requests can retry."]


@pytest.mark.anyio
async def test_shutdown_cancels_an_unfinished_warmup_task() -> None:
    application = FastAPI()
    service = BlockingWarmupService()
    task = main.schedule_embedding_warmup(application, service, enabled=True)

    assert task is not None
    await asyncio.wait_for(service.started.wait(), timeout=1)
    await main.stop_embedding_warmup(application)

    assert task.cancelled()
    assert service.cancelled is True
