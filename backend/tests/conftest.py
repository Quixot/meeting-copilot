"""Shared safety boundary for tests that clear database tables."""

import os

import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool


def require_destructive_test_database(url: str) -> str:
    """Reject every database except an explicitly named disposable *_test database."""
    try:
        parsed_url = make_url(url)
    except ArgumentError as error:
        raise ValueError("KB_TEST_DATABASE_URL must be a valid database URL.") from error
    database_name = parsed_url.database or ""
    if parsed_url.drivername != "postgresql+asyncpg":
        raise ValueError("KB_TEST_DATABASE_URL must use postgresql+asyncpg.")
    if not database_name.endswith("_test"):
        raise ValueError(
            f"Refusing destructive test cleanup on database {database_name!r}; "
            "KB_TEST_DATABASE_URL must name a database ending in '_test'."
        )
    return url


def configured_test_database_url() -> str:
    url = os.environ.get("KB_TEST_DATABASE_URL")
    if not url:
        raise ValueError("Set KB_TEST_DATABASE_URL to a migrated PostgreSQL *_test database.")
    return require_destructive_test_database(url)


@pytest.fixture
async def destructive_test_database():
    """Create sessions only after checking the explicit destructive-test URL."""
    if not os.environ.get("KB_TEST_DATABASE_URL"):
        pytest.skip("Set KB_TEST_DATABASE_URL to a migrated PostgreSQL *_test database.")
    url = configured_test_database_url()
    engine = create_async_engine(url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        yield sessions, engine
    finally:
        await engine.dispose()
