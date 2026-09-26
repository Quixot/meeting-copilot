import sqlalchemy as sa

from alembic import op

revision = "0002_skills"
down_revision = "0001_knowledge_base"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "skills",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("description", sa.String(500)),
        sa.Column("instructions", sa.Text(), nullable=False),
        sa.Column("version", sa.String(50)),
        sa.Column("source_filename", sa.String(255), nullable=False),
        sa.Column("content_sha256", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_skills_content_sha256", "skills", ["content_sha256"], unique=True)


def downgrade():
    op.drop_table("skills")
