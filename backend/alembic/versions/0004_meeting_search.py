"""Add a weighted PostgreSQL full-text index for persisted meetings."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import TSVECTOR

from alembic import op

revision = "0004_meeting_search"
down_revision = "0003_meeting_history"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "meetings",
        sa.Column(
            "search_vector", TSVECTOR(), nullable=False, server_default=sa.text("''::tsvector")
        ),
    )
    op.execute(
        """
        CREATE FUNCTION meeting_search_document(target_meeting_id uuid)
        RETURNS tsvector
        LANGUAGE sql STABLE
        AS $$
            SELECT
                setweight(
                    COALESCE((
                        SELECT jsonb_to_tsvector(
                            'simple',
                            a.decisions || a.action_items || a.unresolved_questions,
                            '["string"]'::jsonb
                        )
                        FROM meeting_artifacts AS a
                        WHERE a.meeting_id = target_meeting_id
                    ), ''::tsvector),
                    'A'
                ) ||
                setweight(
                    to_tsvector('simple', COALESCE((
                        SELECT a.summary FROM meeting_artifacts AS a
                        WHERE a.meeting_id = target_meeting_id
                    ), '')),
                    'B'
                ) ||
                setweight(
                    to_tsvector('simple', COALESCE((
                        SELECT string_agg(u.text, ' ' ORDER BY u.sequence)
                        FROM meeting_utterances AS u
                        WHERE u.meeting_id = target_meeting_id
                    ), '')),
                    'C'
                )
        $$
        """
    )
    op.execute("UPDATE meetings SET search_vector = meeting_search_document(id)")
    op.create_index(
        "ix_meetings_search_vector", "meetings", ["search_vector"], postgresql_using="gin"
    )


def downgrade():
    op.drop_index("ix_meetings_search_vector", table_name="meetings")
    op.execute("DROP FUNCTION meeting_search_document(uuid)")
    op.drop_column("meetings", "search_vector")
