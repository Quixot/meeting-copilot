from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI

from meeting_copilot_backend import main


class BlockingTranscriptionService:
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


@pytest.mark.anyio
async def test_disabled_stt_warmup_does_not_schedule_model_loading() -> None:
    application = FastAPI()
    service = BlockingTranscriptionService()

    task = main.schedule_transcription_warmup(application, service, enabled=False)
    await asyncio.sleep(0)

    assert task is None
    assert service.calls == 0


@pytest.mark.anyio
async def test_enabled_stt_warmup_is_background_and_cancellable() -> None:
    application = FastAPI()
    service = BlockingTranscriptionService()

    task = main.schedule_transcription_warmup(application, service, enabled=True)

    assert task is application.state.transcription_warmup_task
    await asyncio.wait_for(service.started.wait(), timeout=1)
    assert not task.done()
    await main.stop_transcription_warmup(application)
    assert task.cancelled()
    assert service.cancelled is True


@pytest.mark.anyio
async def test_stt_warmup_failure_is_recoverable(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingService:
        async def warmup(self) -> None:
            raise RuntimeError("model unavailable")

    messages: list[str] = []
    monkeypatch.setattr(main.logger, "exception", lambda message: messages.append(message))
    task = main.schedule_transcription_warmup(FastAPI(), FailingService(), enabled=True)

    assert task is not None
    await task
    assert messages == ["STT warmup failed; later transcription can retry."]
