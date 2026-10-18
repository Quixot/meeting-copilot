"""Materialize persisted meeting artifact actions for user workflow state."""

import sqlalchemy as sa

from alembic import op

revision = "0005_meeting_action_items"
down_revision = "0004_meeting_search"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "meeting_action_items",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column(
            "meeting_id",
            sa.UUID(),
            sa.ForeignKey("meetings.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("source_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("owner", sa.Text()),
        sa.Column("due", sa.Text()),
        sa.Column("status", sa.String(20), nullable=False, server_default="open"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.UniqueConstraint("meeting_id", "source_index", name="uq_meeting_action_items_source"),
        sa.CheckConstraint("source_index >= 0", name="ck_meeting_action_items_source_index"),
        sa.CheckConstraint(
            "status IN ('open', 'completed')", name="ck_meeting_action_items_status"
        ),
    )
    op.create_index("ix_meeting_action_items_meeting_id", "meeting_action_items", ["meeting_id"])


def downgrade():
    op.drop_index("ix_meeting_action_items_meeting_id", table_name="meeting_action_items")
    op.drop_table("meeting_action_items")
