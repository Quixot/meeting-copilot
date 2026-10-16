"""OpenAI-compatible structured provider for post-meeting artifacts."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    MeetingArtifact,
    MeetingArtifactProvider,
    MeetingArtifactRequest,
)


@dataclass(frozen=True)
class ArtifactProviderConfig:
    provider: str = os.getenv("ARTIFACT_PROVIDER", os.getenv("SUGGESTION_PROVIDER", "fake"))
    base_url: str = os.getenv(
        "ARTIFACT_BASE_URL", os.getenv("SUGGESTION_BASE_URL", "http://127.0.0.1:1234/v1")
    )
    model: str = os.getenv("ARTIFACT_MODEL", os.getenv("SUGGESTION_MODEL", "openai/gpt-oss-20b"))
    api_key: str = os.getenv("ARTIFACT_API_KEY", os.getenv("SUGGESTION_API_KEY", "lm-studio"))
    timeout_seconds: float = float(os.getenv("ARTIFACT_TIMEOUT_SECONDS", "60"))


class GeneratedTextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class GeneratedActionItem(GeneratedTextItem):
    owner: str | None
    due: str | None


class GeneratedArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str
    decisions: list[GeneratedTextItem] = Field(max_length=12)
    action_items: list[GeneratedActionItem] = Field(max_length=20)
    unresolved_questions: list[GeneratedTextItem] = Field(max_length=12)


def _text_items(items: list[GeneratedTextItem]) -> list[ArtifactTextItem]:
    result: list[ArtifactTextItem] = []
    seen: set[str] = set()
    for item in items:
        text = " ".join(item.text.split())
        key = text.casefold()
        if text and key not in seen:
            result.append(ArtifactTextItem(text=text))
            seen.add(key)
    return result


def normalize_artifact(
    generated: GeneratedArtifact, transcript: str | None = None
) -> MeetingArtifact:
    summary = " ".join(generated.summary.split())
    if not summary:
        raise ValueError("Meeting artifact summary must be non-empty")
    actions: list[ArtifactActionItem] = []
    seen_actions: set[tuple[str, str | None, str | None]] = set()
    source_text = transcript.casefold() if transcript is not None else None
    for item in generated.action_items:
        text = " ".join(item.text.split())
        owner = " ".join(item.owner.split()) if item.owner else None
        due = " ".join(item.due.split()) if item.due else None
        owner = owner or None
        due = due or None
        if owner and (
            owner.casefold() in {"me", "others"}
            or (source_text is not None and owner.casefold() not in source_text)
        ):
            owner = None
        if due and source_text is not None and due.casefold() not in source_text:
            due = None
        key = (
            text.casefold(),
            owner.casefold() if owner else None,
            due.casefold() if due else None,
        )
        if text and key not in seen_actions:
            actions.append(ArtifactActionItem(text=text, owner=owner, due=due))
            seen_actions.add(key)
    return MeetingArtifact(
        summary=summary,
        decisions=_text_items(generated.decisions),
        action_items=actions,
        unresolved_questions=_text_items(generated.unresolved_questions),
    )


class FakeMeetingArtifactProvider:
    async def generate(self, request: MeetingArtifactRequest) -> MeetingArtifact:
        # Echo supplied text only; the fake cannot decide what is a commitment.
        return MeetingArtifact(summary=request.transcript.splitlines()[-1])


class OpenAICompatibleMeetingArtifactProvider:
    def __init__(self, config: ArtifactProviderConfig = ArtifactProviderConfig()) -> None:
        self._config = config
        self._client: object | None = None

    async def generate(self, request: MeetingArtifactRequest) -> MeetingArtifact:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self._config.base_url,
                api_key=self._config.api_key,
                timeout=self._config.timeout_seconds,
            )
        completion = await self._client.chat.completions.create(
            model=self._config.model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_request(request)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "meeting_artifact",
                    "strict": True,
                    "schema": PROVIDER_JSON_SCHEMA,
                },
            },
        )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError("Artifact provider returned empty structured content")
        return normalize_artifact(
            GeneratedArtifact.model_validate(json.loads(content)), request.transcript
        )


def create_meeting_artifact_provider(
    config: ArtifactProviderConfig = ArtifactProviderConfig(),
) -> MeetingArtifactProvider:
    if config.provider == "fake":
        return FakeMeetingArtifactProvider()
    if config.provider == "openai_compatible":
        return OpenAICompatibleMeetingArtifactProvider(config)
    raise ValueError(f"Unsupported artifact provider: {config.provider}")


def render_request(request: MeetingArtifactRequest) -> str:
    prefix = (
        "Earlier utterances were omitted to fit the transcript limit.\n"
        if request.truncated
        else ""
    )
    return f"ACCEPTED MEETING TRANSCRIPT\n{prefix}{request.transcript}"


_TEXT_ITEM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text"],
    "properties": {"text": {"type": "string"}},
}
PROVIDER_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "decisions", "action_items", "unresolved_questions"],
    "properties": {
        "summary": {"type": "string"},
        "decisions": {"type": "array", "maxItems": 12, "items": _TEXT_ITEM_SCHEMA},
        "action_items": {
            "type": "array",
            "maxItems": 20,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "owner", "due"],
                "properties": {
                    "text": {"type": "string"},
                    "owner": {"type": ["string", "null"]},
                    "due": {"type": ["string", "null"]},
                },
            },
        },
        "unresolved_questions": {"type": "array", "maxItems": 12, "items": _TEXT_ITEM_SCHEMA},
    },
}

SYSTEM_PROMPT = "\n".join(
    (
        "Create a concise post-meeting artifact using only the supplied accepted transcript.",
        "Do not use outside knowledge or introduce facts that were not stated in the meeting.",
        "Do not invent decisions, action items, owners, or dates.",
        "A discussed possibility is not a decision. Keep unresolved discussion as a question",
        "only when the transcript actually leaves a question open.",
        "Put every explicit decision in decisions, even when it is also mentioned in summary.",
        "A statement such as 'we decided to use X' is an explicit decision.",
        "Put each distinct stated action or next step in its own action_items entry, including",
        "tasks whose owner or due date was not stated. Do not omit an unassigned task.",
        "Use Me and Others only as channel labels; they are not participant names.",
        "Do not infer an action owner from who spoke. Use null owner or due when unstated.",
        "Preserve the meaning and language of the transcript. Write a short prose summary",
        "without section labels or list formatting; keep the structured lists separate.",
    )
)
