import asyncio

import pytest

from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.retrieval_query_policy import RetrievalQueryStrategy
from meeting_copilot_backend.transcription import TranscriptResult


def transcript(text: str, source: str = "system") -> TranscriptResult:
    return TranscriptResult(source, text, "en", 1000, 10, 0.01)


class Result:
    def __init__(self, text: str) -> None:
        self.text = text

    def model_dump(self, *, mode: str) -> dict[str, str]:
        return {"text": self.text}


@pytest.mark.anyio
async def test_meaningful_context_is_bounded_and_emitted() -> None:
    events: list[dict[str, object]] = []
    queries: list[str] = []

    async def search(query: str, limit: int) -> list[object]:
        queries.append(query)
        return [Result("context")]

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    retriever = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(
            debounce_seconds=0, query_strategy=RetrievalQueryStrategy.CURRENT_ROLLING
        ),
        search,
    )
    for text in ["one two three four", "five six seven eight", "nine ten eleven twelve"]:
        retriever.add(transcript(text))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert queries == ["one two three four five six seven eight nine ten eleven twelve"]
    assert events[0]["type"] == "context.updated"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "text",
    ["yes", "okay", "ok", "right", "thanks", "thank you", "yeah", "yep", "one two three"],
)
async def test_acknowledgements_and_short_context_do_not_search(text: str) -> None:
    called = False

    async def search(query: str, limit: int) -> list[object]:
        nonlocal called
        called = True
        return []

    async def emit(event: dict[str, object]) -> None:
        return None

    retriever = MeetingContextRetriever(
        object(), emit, ContextRetrievalConfig(debounce_seconds=0), search
    )
    retriever.add(transcript(text))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not called


@pytest.mark.anyio
async def test_fourth_utterance_evicts_oldest_and_sources_combine() -> None:
    queries: list[str] = []

    async def search(query: str, limit: int) -> list[object]:
        queries.append(query)
        return []

    async def emit(event: dict[str, object]) -> None:
        return None

    retriever = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(
            debounce_seconds=0, query_strategy=RetrievalQueryStrategy.CURRENT_ROLLING
        ),
        search,
    )
    retriever.add(transcript("old words should leave window", "system"))
    retriever.add(transcript("homepage navigation needs reconsideration", "system"))
    retriever.add(transcript("Commission first design was agreed", "microphone"))
    retriever.add(transcript("new architecture decision discussion", "microphone"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert "old words" not in queries[-1]
    assert "homepage navigation" in queries[-1]
    assert "Commission first" in queries[-1]


@pytest.mark.anyio
async def test_zero_results_and_failure_are_recoverable() -> None:
    events: list[dict[str, object]] = []
    attempts = 0

    async def search(query: str, limit: int) -> list[object]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("offline")
        return []

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    retriever = MeetingContextRetriever(
        object(), emit, ContextRetrievalConfig(debounce_seconds=0), search
    )
    retriever.add(transcript("first meaningful meeting discussion"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    retriever.add(transcript("second meaningful meeting discussion"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert events[0]["type"] == "context.error"
    assert events[-1] == {
        "type": "context.updated",
        "query": "second meaningful meeting discussion",
        "results": [],
    }
