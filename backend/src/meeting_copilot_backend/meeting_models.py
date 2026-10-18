"""Persisted completed meetings, separate from live meeting sessions."""

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from meeting_copilot_backend.knowledge_models import Base


class Meeting(Base):
    __tablename__ = "meetings"
    __table_args__ = (
        CheckConstraint(
            "artifact_status IN ('skipped', 'generating', 'ready', 'failed')",
            name="ck_meetings_artifact_status",
        ),
        Index("ix_meetings_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    artifact_status: Mapped[str] = mapped_column(String(20), nullable=False)
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR, nullable=False, server_default=text("''::tsvector")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    utterances: Mapped[list["MeetingUtterance"]] = relationship(
        cascade="all, delete-orphan", order_by="MeetingUtterance.sequence"
    )
    artifact: Mapped["PersistedMeetingArtifact | None"] = relationship(
        cascade="all, delete-orphan", uselist=False
    )
    materialized_actions: Mapped[list["MeetingActionItem"]] = relationship(
        cascade="all, delete-orphan", order_by="MeetingActionItem.source_index"
    )


class MeetingUtterance(Base):
    __tablename__ = "meeting_utterances"
    __table_args__ = (
        UniqueConstraint("meeting_id", "sequence"),
        CheckConstraint("source IN ('microphone', 'system')", name="ck_meeting_utterances_source"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(20), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PersistedMeetingArtifact(Base):
    __tablename__ = "meeting_artifacts"

    meeting_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("meetings.id", ondelete="CASCADE"), primary_key=True
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    decisions: Mapped[list] = mapped_column(JSONB, nullable=False)
    action_items: Mapped[list] = mapped_column(JSONB, nullable=False)
    unresolved_questions: Mapped[list] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class MeetingActionItem(Base):
    __tablename__ = "meeting_action_items"
    __table_args__ = (
        UniqueConstraint("meeting_id", "source_index", name="uq_meeting_action_items_source"),
        CheckConstraint("source_index >= 0", name="ck_meeting_action_items_source_index"),
        CheckConstraint("status IN ('open', 'completed')", name="ck_meeting_action_items_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    meeting_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("meetings.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    owner: Mapped[str | None] = mapped_column(Text, nullable=True)
    due: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
