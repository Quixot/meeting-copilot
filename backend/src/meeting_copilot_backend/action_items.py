"""Materialized artifact action items and user-managed completion state."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from meeting_copilot_backend.meeting_artifacts import MeetingArtifact
from meeting_copilot_backend.meeting_models import (
    Meeting,
    MeetingActionItem,
    PersistedMeetingArtifact,
)

logger = logging.getLogger("meeting_copilot_backend.action_items")
ActionStatus = Literal["open", "completed"]
ActionFilter = Literal["open", "completed", "all"]


class ActionItemResponse(BaseModel):
    id: UUID
    meeting_id: UUID
    source_index: int
    text: str
    owner: str | None
    due: str | None
    status: ActionStatus
    created_at: datetime
    completed_at: datetime | None
    updated_at: datetime
    source_meeting_title: str
    source_meeting_ended_at: datetime


class ActionItemStatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: ActionStatus


def action_response(item: MeetingActionItem, meeting: Meeting) -> ActionItemResponse:
    return ActionItemResponse(
        id=item.id,
        meeting_id=item.meeting_id,
        source_index=item.source_index,
        text=item.text,
        owner=item.owner,
        due=item.due,
        status=item.status,
        created_at=item.created_at,
        completed_at=item.completed_at,
        updated_at=item.updated_at,
        source_meeting_title=meeting.title or f"Meeting {meeting.started_at:%d %b %Y, %H:%M}",
        source_meeting_ended_at=meeting.ended_at,
    )


class ActionItemRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def materialize(
        self, session: AsyncSession, meeting_id: UUID, artifact: MeetingArtifact
    ) -> tuple[int, int]:
        """Insert source-indexed actions without replacing existing workflow state."""
        values = [
            {
                "id": uuid4(),
                "meeting_id": meeting_id,
                "source_index": index,
                "text": item.text,
                "owner": item.owner,
                "due": item.due,
                "status": "open",
            }
            for index, item in enumerate(artifact.action_items)
        ]
        if not values:
            return 0, 0
        statement = (
            insert(MeetingActionItem)
            .values(values)
            .on_conflict_do_nothing(index_elements=["meeting_id", "source_index"])
            .returning(MeetingActionItem.id)
        )
        created = len((await session.scalars(statement)).all())
        duplicates = len(values) - created
        return created, duplicates

    async def list_items(
        self, status: ActionFilter = "open", limit: int = 20, offset: int = 0
    ) -> list[ActionItemResponse]:
        statement = select(MeetingActionItem, Meeting).join(Meeting)
        if status != "all":
            statement = statement.where(MeetingActionItem.status == status)
        statement = (
            statement.order_by(
                Meeting.ended_at.desc(), Meeting.id.desc(), MeetingActionItem.source_index.asc()
            )
            .limit(limit)
            .offset(offset)
        )
        async with self._sessions() as session:
            rows = (await session.execute(statement)).all()
        return [action_response(item, meeting) for item, meeting in rows]

    async def update_status(self, item_id: UUID, status: ActionStatus) -> ActionItemResponse | None:
        async with self._sessions() as session, session.begin():
            row = (
                await session.execute(
                    select(MeetingActionItem, Meeting)
                    .join(Meeting)
                    .where(MeetingActionItem.id == item_id)
                    .with_for_update(of=MeetingActionItem)
                )
            ).one_or_none()
            if row is None:
                return None
            item, meeting = row
            previous = item.status
            if previous != status:
                now = datetime.now(timezone.utc)
                item.status = status
                item.completed_at = now if status == "completed" else None
                item.updated_at = now
                await session.flush()
            response = action_response(item, meeting)
        logger.info(
            "Action item status updated item_id=%s previous_status=%s new_status=%s",
            item_id,
            previous,
            status,
        )
        return response

    async def backfill(self, batch_size: int = 100) -> tuple[int, int]:
        """Materialize historical ready artifacts in stable ID order, idempotently."""
        cursor: UUID | None = None
        created_total = duplicate_total = 0
        while True:
            batch_results: list[tuple[UUID, int, int]] = []
            async with self._sessions() as session, session.begin():
                statement = (
                    select(PersistedMeetingArtifact)
                    .join(Meeting)
                    .where(Meeting.artifact_status == "ready")
                    .order_by(PersistedMeetingArtifact.meeting_id)
                    .limit(batch_size)
                )
                if cursor is not None:
                    statement = statement.where(PersistedMeetingArtifact.meeting_id > cursor)
                artifacts = (await session.scalars(statement)).all()
                for source in artifacts:
                    artifact = MeetingArtifact.model_validate(
                        {
                            "summary": source.summary,
                            "decisions": source.decisions,
                            "action_items": source.action_items,
                            "unresolved_questions": source.unresolved_questions,
                        }
                    )
                    created, duplicates = await self.materialize(
                        session, source.meeting_id, artifact
                    )
                    batch_results.append((source.meeting_id, created, duplicates))
                    created_total += created
                    duplicate_total += duplicates
                if artifacts:
                    cursor = artifacts[-1].meeting_id
            for meeting_id, created, duplicates in batch_results:
                logger.info(
                    "Action item backfill meeting_id=%s materialized=%s duplicate=%s",
                    meeting_id,
                    created,
                    duplicates,
                )
            if len(artifacts) < batch_size:
                break
        logger.info(
            "Action item backfill complete created=%s duplicate=%s",
            created_total,
            duplicate_total,
        )
        return created_total, duplicate_total
