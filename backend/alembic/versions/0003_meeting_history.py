"""Persist completed meetings and accepted transcripts."""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0003_meeting_history"
down_revision = "0002_skills"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "meetings",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("session_id", sa.Text(), nullable=False, unique=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("title", sa.String(255)),
        sa.Column("artifact_status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.CheckConstraint(
            "artifact_status IN ('skipped', 'generating', 'ready', 'failed')",
            name="ck_meetings_artifact_status",
        ),
    )
    op.create_table(
        "meeting_utterances",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column(
            "meeting_id",
            sa.UUID(),
            sa.ForeignKey("meetings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(20), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("ended_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.UniqueConstraint("meeting_id", "sequence"),
        sa.CheckConstraint(
            "source IN ('microphone', 'system')", name="ck_meeting_utterances_source"
        ),
    )
    op.create_index("ix_meeting_utterances_meeting_id", "meeting_utterances", ["meeting_id"])
    op.create_table(
        "meeting_artifacts",
        sa.Column(
            "meeting_id",
            sa.UUID(),
            sa.ForeignKey("meetings.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("decisions", postgresql.JSONB(), nullable=False),
        sa.Column("action_items", postgresql.JSONB(), nullable=False),
        sa.Column("unresolved_questions", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )


def downgrade():
    op.drop_table("meeting_artifacts")
    op.drop_index("ix_meeting_utterances_meeting_id", table_name="meeting_utterances")
    op.drop_table("meeting_utterances")
    op.drop_table("meetings")
