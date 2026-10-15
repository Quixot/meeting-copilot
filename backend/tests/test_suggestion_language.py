"""Language policy tests with no model, hardware, or database access."""

import json
import logging

import pytest
from pydantic import ValidationError

from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.suggestion_provider import SYSTEM_PROMPT, render_request
from meeting_copilot_backend.suggestions import (
    MeetingUtterance,
    SuggestionConfig,
    SuggestionRequest,
    SuggestionResponse,
)
from meeting_copilot_backend.transcription import TranscriptionConfig


@pytest.mark.parametrize(("language", "name"), [("en", "English"), ("ru", "Russian")])
def test_prompt_explicitly_requests_the_meeting_language(language: str, name: str) -> None:
    request = SuggestionRequest(
        utterances=[MeetingUtterance(source="microphone", text="Docker Compose и Alembic")],
        context_results=[],
        language=language,
    )
    prompt = render_request(request, "FastAPI PostgreSQL SQLite")

    assert f"Generate all natural-language suggestion text in {name}." in prompt
    assert "Docker Compose и Alembic" in prompt
    assert "FastAPI PostgreSQL SQLite" in prompt
    assert request.model_dump()["language"] == language
    assert "Preserve technical identifiers" in SYSTEM_PROMPT
    assert "Do not translate or" in SYSTEM_PROMPT
    assert "kind values and evidence references unchanged" in SYSTEM_PROMPT
    assert "not an exhaustive vocabulary" in SYSTEM_PROMPT


def test_existing_requests_default_to_explicit_english() -> None:
    request = SuggestionRequest(utterances=[], context_results=[])
    assert request.language == "en"
    assert "suggestion text in English." in render_request(request, "")


@pytest.mark.parametrize("language", [None, "", "auto", "fr", "RU"])
def test_unsupported_language_is_rejected_without_detection_or_fallback(language: object) -> None:
    with pytest.raises(ValidationError):
        SuggestionRequest(utterances=[], context_results=[], language=language)
    with pytest.raises(ValidationError):
        MeetingSessionRegistry(object(), language=language)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("profile", "language"), [("cpu", "en"), ("cuda", "en"), ("cuda_ru", "ru")]
)
async def test_resolved_profile_language_reaches_session_generator(
    profile: str,
    language: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = logging.getLogger("meeting_copilot_backend.suggestions")
    # Capture directly: importing main in another test configures a non-propagating parent.
    monkeypatch.setattr(target, "handlers", [*target.handlers, caplog.handler])
    requests: list[SuggestionRequest] = []
    events: list[dict[str, object]] = []

    class CaptureGenerator:
        async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
            requests.append(request)
            return SuggestionResponse()

    async def emit(event: dict[str, object]) -> None:
        events.append(event)

    config = TranscriptionConfig.from_environment({"STT_PROFILE": profile})
    registry = MeetingSessionRegistry(object(), language=config.language)
    connection = object()
    registry.activate("meeting", "microphone", connection, emit)
    state = registry._sessions["meeting"]
    state.suggestions._generator = CaptureGenerator()
    registry.add_utterance("meeting", "microphone", "Секретный текст для теста")
    with caplog.at_level("INFO", logger="meeting_copilot_backend.suggestions"):
        # Exercise the real context.updated path without a real debounce wait.
        state.suggestions._config = SuggestionConfig(debounce_seconds=0)
        await registry._emit("meeting", {"type": "context.updated", "results": []})
        assert state.suggestions._task is not None
        await state.suggestions._task

    assert state.language == language
    assert requests[0].language == language
    assert f"language={language}" in caplog.text
    assert "Секретный текст" not in caplog.text
    assert events[-1]["type"] == "suggestion.updated"
    assert "language" not in json.dumps(events[-1])  # Wire schema remains unchanged.
    await registry.deactivate("meeting", "microphone", connection)
