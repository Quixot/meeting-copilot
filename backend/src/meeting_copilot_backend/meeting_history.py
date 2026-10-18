"""Persistence and read models for completed meeting history."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field
from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from meeting_copilot_backend.action_items import ActionItemRepository
from meeting_copilot_backend.meeting_artifacts import ArtifactUtterance, MeetingArtifact
from meeting_copilot_backend.meeting_models import (
    Meeting,
    MeetingUtterance,
    PersistedMeetingArtifact,
)

logger = logging.getLogger("meeting_copilot_backend.meeting_history")
ArtifactStatus = Literal["skipped", "generating", "ready", "failed"]


class MeetingSummary(BaseModel):
    id: UUID
    started_at: datetime
    ended_at: datetime
    title: str
    artifact_status: ArtifactStatus


class MeetingSearchResult(MeetingSummary):
    summary_preview: str | None = None


class MeetingTranscriptEntry(BaseModel):
    sequence: int
    source: Literal["microphone", "system"]
    text: str
    started_at: datetime | None = None
    ended_at: datetime | None = None


class MeetingDetail(MeetingSummary):
    transcript: list[MeetingTranscriptEntry] = Field(default_factory=list)
    artifact: MeetingArtifact | None = None


@dataclass(frozen=True)
class PersistedMeeting:
    id: UUID
    created: bool


def display_title(meeting: Meeting) -> str:
    return meeting.title or f"Meeting {meeting.started_at:%d %b %Y, %H:%M}"


def meeting_summary(meeting: Meeting) -> MeetingSummary:
    return MeetingSummary(
        id=meeting.id,
        started_at=meeting.started_at,
        ended_at=meeting.ended_at,
        title=display_title(meeting),
        artifact_status=meeting.artifact_status,
    )


_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "any",
        "are",
        "decide",
        "decided",
        "decision",
        "decisions",
        "did",
        "do",
        "does",
        "due",
        "find",
        "for",
        "had",
        "has",
        "have",
        "in",
        "is",
        "me",
        "meeting",
        "meetings",
        "of",
        "on",
        "or",
        "question",
        "questions",
        "show",
        "something",
        "the",
        "there",
        "to",
        "unresolved",
        "was",
        "we",
        "were",
        "what",
        "where",
        "with",
        "о",
        "об",
        "про",
        "в",
        "на",
        "и",
        "или",
        "что",
        "мы",
        "где",
        "когда",
        "был",
        "была",
        "были",
        "есть",
        "найди",
        "покажи",
        "встреча",
        "встречу",
    }
)


def normalize_search_query(query: str) -> str:
    """Keep ordinary EN/RU words and remove only common question scaffolding."""
    if not query.strip():
        raise ValueError("Search query must not be blank.")
    tokens = [
        token.casefold()
        for token in re.findall(r"\w+", query, flags=re.UNICODE)
        if token.casefold() not in _QUERY_STOPWORDS
    ]
    return " ".join(tokens)


class MeetingHistoryRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions
        self._actions = ActionItemRepository(sessions)

    async def finalize(
        self,
        session_id: str,
        started_at: datetime,
        ended_at: datetime,
        utterances: list[ArtifactUtterance],
        *,
        generate_artifact: bool,
    ) -> PersistedMeeting:
        meeting_id = uuid4()
        async with self._sessions() as session, session.begin():
            result = await session.execute(
                insert(Meeting)
                .values(
                    id=meeting_id,
                    session_id=session_id,
                    started_at=started_at,
                    ended_at=ended_at,
                    artifact_status="generating" if generate_artifact else "skipped",
                )
                .on_conflict_do_nothing(index_elements=[Meeting.session_id])
                .returning(Meeting.id)
            )
            created_id = result.scalar_one_or_none()
            if created_id is not None:
                session.add_all(
                    MeetingUtterance(
                        meeting_id=meeting_id,
                        sequence=index,
                        source=item.source,
                        text=item.text,
                    )
                    for index, item in enumerate(utterances)
                )
                await session.flush()
                await session.execute(
                    update(Meeting)
                    .where(Meeting.id == meeting_id)
                    .values(search_vector=func.meeting_search_document(meeting_id))
                )
                created = True
            else:
                meeting_id = await session.scalar(
                    select(Meeting.id).where(Meeting.session_id == session_id)
                )
                assert meeting_id is not None
                created = False
        logger.info(
            "Meeting persisted session_id=%s meeting_id=%s utterance_count=%s idempotent_hit=%s",
            session_id,
            meeting_id,
            len(utterances),
            not created,
        )
        return PersistedMeeting(meeting_id, created)

    async def store_artifact(
        self, meeting_id: UUID, session_id: str, artifact: MeetingArtifact
    ) -> None:
        async with self._sessions() as session, session.begin():
            result = await session.execute(
                update(Meeting)
                .where(
                    Meeting.id == meeting_id,
                    Meeting.session_id == session_id,
                    Meeting.artifact_status == "generating",
                )
                .values(artifact_status="ready")
                .returning(Meeting.id)
            )
            if result.scalar_one_or_none() is None:
                logger.info(
                    "Meeting artifact idempotent_hit session_id=%s meeting_id=%s "
                    "action_items_skipped=%s",
                    session_id,
                    meeting_id,
                    len(artifact.action_items),
                )
                return
            session.add(
                PersistedMeetingArtifact(
                    meeting_id=meeting_id,
                    **artifact.model_dump(mode="json"),
                )
            )
            await session.flush()
            created_actions, duplicate_actions = await self._actions.materialize(
                session, meeting_id, artifact
            )
            await session.execute(
                update(Meeting)
                .where(Meeting.id == meeting_id)
                .values(search_vector=func.meeting_search_document(meeting_id))
            )
        logger.info(
            "Meeting artifact persisted session_id=%s meeting_id=%s artifact_status=ready "
            "action_items_materialized=%s action_items_duplicate=%s",
            session_id,
            meeting_id,
            created_actions,
            duplicate_actions,
        )

    async def mark_artifact_failed(self, meeting_id: UUID, session_id: str) -> None:
        async with self._sessions() as session, session.begin():
            await session.execute(
                update(Meeting)
                .where(
                    Meeting.id == meeting_id,
                    Meeting.session_id == session_id,
                    Meeting.artifact_status == "generating",
                )
                .values(artifact_status="failed")
            )
        logger.info(
            "Meeting artifact persisted session_id=%s meeting_id=%s artifact_status=failed",
            session_id,
            meeting_id,
        )

    async def list_meetings(self, limit: int, offset: int) -> list[MeetingSummary]:
        async with self._sessions() as session:
            meetings = (
                await session.scalars(
                    select(Meeting)
                    .order_by(Meeting.ended_at.desc(), Meeting.id.desc())
                    .limit(limit)
                    .offset(offset)
                )
            ).all()
        logger.info(
            "Meeting history fetched count=%s limit=%s offset=%s", len(meetings), limit, offset
        )
        return [meeting_summary(meeting) for meeting in meetings]

    async def search_meetings(
        self, query: str, limit: int, offset: int
    ) -> list[MeetingSearchResult]:
        normalized = normalize_search_query(query)
        if not normalized:
            return []
        tsquery = func.plainto_tsquery(text("'simple'::regconfig"), normalized)
        rank = func.ts_rank_cd(Meeting.search_vector, tsquery)
        started = perf_counter()
        async with self._sessions() as session:
            rows = (
                await session.execute(
                    select(Meeting, PersistedMeetingArtifact.summary)
                    .outerjoin(PersistedMeetingArtifact)
                    .where(Meeting.search_vector.op("@@")(tsquery))
                    .order_by(rank.desc(), Meeting.ended_at.desc(), Meeting.id.desc())
                    .limit(limit)
                    .offset(offset)
                )
            ).all()
        logger.info(
            "Meeting search results=%s query_terms=%s elapsed_ms=%.2f",
            len(rows),
            len(normalized.split()),
            (perf_counter() - started) * 1000,
        )
        return [
            MeetingSearchResult(
                **meeting_summary(meeting).model_dump(),
                summary_preview=" ".join(summary.split())[:180] if summary else None,
            )
            for meeting, summary in rows
        ]

    async def get_meeting(self, meeting_id: UUID) -> MeetingDetail | None:
        async with self._sessions() as session:
            meeting = await session.scalar(
                select(Meeting)
                .where(Meeting.id == meeting_id)
                .options(selectinload(Meeting.utterances), selectinload(Meeting.artifact))
            )
            if meeting is None:
                logger.info("Meeting history detail fetched meeting_id=%s count=0", meeting_id)
                return None
            summary = meeting_summary(meeting)
            artifact = None
            if meeting.artifact_status == "ready" and meeting.artifact is not None:
                artifact = MeetingArtifact.model_validate(
                    {
                        "summary": meeting.artifact.summary,
                        "decisions": meeting.artifact.decisions,
                        "action_items": meeting.artifact.action_items,
                        "unresolved_questions": meeting.artifact.unresolved_questions,
                    }
                )
            detail = MeetingDetail(
                **summary.model_dump(),
                transcript=[
                    MeetingTranscriptEntry.model_validate(item, from_attributes=True)
                    for item in meeting.utterances
                ],
                artifact=artifact,
            )
        logger.info("Meeting history detail fetched meeting_id=%s count=1", meeting_id)
        return detail
