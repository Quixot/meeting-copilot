"""Model-free and database-free checks for destructive integration test isolation."""

import inspect

import conftest
import pytest


def test_normal_development_database_is_rejected() -> None:
    with pytest.raises(ValueError, match="database 'meeting_copilot'"):
        conftest.require_destructive_test_database(
            "postgresql+asyncpg://user:password@127.0.0.1/meeting_copilot"
        )


def test_explicit_test_database_is_accepted() -> None:
    url = "postgresql+asyncpg://user:password@127.0.0.1/meeting_copilot_test"
    assert conftest.require_destructive_test_database(url) == url


def test_non_postgresql_test_named_database_is_rejected() -> None:
    with pytest.raises(ValueError, match="postgresql\\+asyncpg"):
        conftest.require_destructive_test_database("sqlite:///meeting_copilot_test")


def test_missing_explicit_url_never_falls_back_to_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KB_TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql+asyncpg://user:password@127.0.0.1/meeting_copilot"
    )
    with pytest.raises(ValueError, match="Set KB_TEST_DATABASE_URL"):
        conftest.configured_test_database_url()


@pytest.mark.anyio
async def test_invalid_url_is_rejected_before_engine_or_session_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "KB_TEST_DATABASE_URL", "postgresql+asyncpg://user:password@127.0.0.1/meeting_copilot"
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid URL reached engine or session construction")

    monkeypatch.setattr(conftest, "create_async_engine", forbidden)
    monkeypatch.setattr(conftest, "async_sessionmaker", forbidden)
    fixture = conftest.destructive_test_database.__wrapped__()
    with pytest.raises(ValueError, match="database 'meeting_copilot'"):
        await anext(fixture)


@pytest.mark.anyio
async def test_missing_test_url_skips_before_engine_or_session_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KB_TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql+asyncpg://user:password@127.0.0.1/meeting_copilot"
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Missing test URL reached engine or session construction")

    monkeypatch.setattr(conftest, "create_async_engine", forbidden)
    monkeypatch.setattr(conftest, "async_sessionmaker", forbidden)
    fixture = conftest.destructive_test_database.__wrapped__()
    with pytest.raises(pytest.skip.Exception, match="Set KB_TEST_DATABASE_URL"):
        await anext(fixture)


def test_every_destructive_fixture_depends_on_shared_guard() -> None:
    from test_embedding_migration import database
    from test_knowledge_database import isolated_database as knowledge_database
    from test_knowledge_retrieval import isolated_database as knowledge_retrieval
    from test_skills_api import skills_api

    for fixture in (database, knowledge_database, knowledge_retrieval, skills_api):
        assert "destructive_test_database" in inspect.signature(fixture).parameters
