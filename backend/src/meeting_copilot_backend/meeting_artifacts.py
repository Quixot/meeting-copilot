"""Session-scoped post-meeting artifact generation."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Awaitable, Callable, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger("meeting_copilot_backend.artifacts")
Emitter = Callable[[dict[str, object]], Awaitable[None]]


class ArtifactUtterance(BaseModel):
    source: Literal["microphone", "system"]
    text: str


class ArtifactTextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str

    @field_validator("text")
    @classmethod
    def nonempty_text(cls, value: str) -> str:
        text = " ".join(value.split())
        if not text:
            raise ValueError("Artifact item text must be non-empty")
        return text


class ArtifactActionItem(ArtifactTextItem):
    owner: str | None = None
    due: str | None = None


class MeetingArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str
    decisions: list[ArtifactTextItem] = Field(default_factory=list, max_length=12)
    action_items: list[ArtifactActionItem] = Field(default_factory=list, max_length=20)
    unresolved_questions: list[ArtifactTextItem] = Field(default_factory=list, max_length=12)

    @field_validator("summary")
    @classmethod
    def nonempty_summary(cls, value: str) -> str:
        summary = " ".join(value.split())
        if not summary:
            raise ValueError("Meeting artifact summary must be non-empty")
        return summary


class MeetingArtifactRequest(BaseModel):
    session_id: str
    transcript: str
    accepted_utterance_count: int
    truncated: bool


class MeetingArtifactProvider(Protocol):
    async def generate(self, request: MeetingArtifactRequest) -> MeetingArtifact: ...


@dataclass(frozen=True)
class ArtifactConfig:
    max_transcript_chars: int = 12_000
    minimum_words: int = 12

    def __post_init__(self) -> None:
        if self.max_transcript_chars < 256:
            raise ValueError("ARTIFACT_MAX_TRANSCRIPT_CHARS must be at least 256")
        if self.minimum_words < 1:
            raise ValueError("Artifact minimum_words must be positive")

    @classmethod
    def from_environment(cls) -> ArtifactConfig:
        return cls(max_transcript_chars=int(os.getenv("ARTIFACT_MAX_TRANSCRIPT_CHARS", "12000")))


@dataclass(frozen=True)
class PreparedTranscript:
    text: str
    accepted_utterance_count: int
    truncated: bool


def prepare_transcript(
    utterances: list[ArtifactUtterance], config: ArtifactConfig
) -> PreparedTranscript | None:
    """Keep the newest utterances within a strict character cap, in source order."""
    meaningful = [item for item in utterances if item.text.strip()]
    if sum(len(re.findall(r"\w+", item.text, flags=re.UNICODE)) for item in meaningful) < (
        config.minimum_words
    ):
        return None
    lines = [
        f"{'Me' if item.source == 'microphone' else 'Others'}: {item.text.strip()}"
        for item in meaningful
    ]
    selected: list[str] = []
    remaining = config.max_transcript_chars
    for line in reversed(lines):
        cost = len(line) + (1 if selected else 0)
        if cost <= remaining:
            selected.append(line)
            remaining -= cost
            continue
        if not selected:
            label, body = line.split(": ", 1)
            marker = f"{label}: [earlier words omitted] "
            selected.append(marker + body[-(config.max_transcript_chars - len(marker)) :])
        break
    selected.reverse()
    text = "\n".join(selected)
    return PreparedTranscript(
        text=text,
        accepted_utterance_count=len(meaningful),
        truncated=len(selected) < len(lines) or text != "\n".join(lines),
    )


class MeetingArtifactCoordinator:
    def __init__(
        self,
        provider: MeetingArtifactProvider,
        config: ArtifactConfig = ArtifactConfig(),
    ) -> None:
        self._provider = provider
        self._config = config

    async def complete(
        self,
        session_id: str,
        utterances: list[ArtifactUtterance],
        emit: Emitter,
        *,
        on_ready: Callable[[MeetingArtifact], Awaitable[None]] | None = None,
        on_failed: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        prepared = prepare_transcript(utterances, self._config)
        if prepared is None:
            logger.info(
                "Meeting artifact session=%s lifecycle=skipped accepted_utterances=%s",
                session_id,
                len(utterances),
            )
            return
        request = MeetingArtifactRequest(
            session_id=session_id,
            transcript=prepared.text,
            accepted_utterance_count=prepared.accepted_utterance_count,
            truncated=prepared.truncated,
        )
        logger.info(
            "Meeting artifact session=%s lifecycle=generating accepted_utterances=%s "
            "payload_chars=%s truncated=%s",
            session_id,
            request.accepted_utterance_count,
            len(request.transcript),
            request.truncated,
        )
        try:
            await emit({"type": "meeting.artifact.started", "session_id": session_id})
        except RuntimeError:
            logger.info("Meeting artifact session=%s lifecycle=delivery_lost", session_id)
        started = perf_counter()
        try:
            generated = await self._provider.generate(request)
            artifact = MeetingArtifact.model_validate(generated.model_dump(mode="json"))
        except Exception:
            logger.exception(
                "Meeting artifact session=%s lifecycle=failed provider_ms=%.2f",
                session_id,
                (perf_counter() - started) * 1000,
            )
            if on_failed is not None:
                await on_failed()
            try:
                await emit(
                    {
                        "type": "meeting.artifact.error",
                        "session_id": session_id,
                        "message": "Meeting summary is unavailable.",
                    }
                )
            except RuntimeError:
                pass
            return
        if on_ready is not None:
            try:
                await on_ready(artifact)
            except Exception:
                logger.exception(
                    "Meeting artifact session=%s lifecycle=persistence_failed", session_id
                )
                if on_failed is not None:
                    await on_failed()
                try:
                    await emit(
                        {
                            "type": "meeting.artifact.error",
                            "session_id": session_id,
                            "message": "Meeting summary is unavailable.",
                        }
                    )
                except RuntimeError:
                    pass
                return
        logger.info(
            "Meeting artifact session=%s lifecycle=ready provider_ms=%.2f decisions=%s "
            "action_items=%s unresolved_questions=%s",
            session_id,
            (perf_counter() - started) * 1000,
            len(artifact.decisions),
            len(artifact.action_items),
            len(artifact.unresolved_questions),
        )
        try:
            await emit(
                {
                    "type": "meeting.artifact.updated",
                    "session_id": session_id,
                    "artifact": artifact.model_dump(mode="json"),
                }
            )
        except RuntimeError:
            logger.info("Meeting artifact session=%s lifecycle=delivery_lost", session_id)
