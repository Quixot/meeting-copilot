from meeting_copilot_backend.alembic_config import migration_url, sanitized_target


def test_migration_url_precedence(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://env/db")
    assert migration_url({"database_url": "postgresql://cli/db"}, "postgresql://ini/db").endswith(
        "cli/db"
    )
    assert migration_url({}, "postgresql://ini/db").endswith("env/db")
    monkeypatch.delenv("DATABASE_URL")
    assert migration_url({}, "postgresql://ini/db").endswith("ini/db")


def test_sanitized_target_hides_password():
    assert sanitized_target("postgresql://user:secret@localhost:5432/test") == "localhost:5432/test"
