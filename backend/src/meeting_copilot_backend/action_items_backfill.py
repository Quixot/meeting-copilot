"""Explicit, idempotent backfill of actions from already persisted artifacts."""

from __future__ import annotations

import argparse
import asyncio

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from meeting_copilot_backend.action_items import ActionItemRepository


def checked_database_url(url: str, allow_non_test_database: bool) -> str:
    try:
        parsed = make_url(url)
    except ArgumentError as error:
        raise ValueError("Backfill requires a valid explicit database URL.") from error
    if parsed.drivername != "postgresql+asyncpg" or not parsed.database:
        raise ValueError("Backfill requires an explicit postgresql+asyncpg database URL.")
    if not parsed.database.endswith("_test") and not allow_non_test_database:
        raise ValueError("Non-test backfill requires --allow-non-test-database.")
    return url


async def run(url: str) -> tuple[int, int]:
    engine = create_async_engine(url, poolclass=NullPool)
    try:
        repository = ActionItemRepository(async_sessionmaker(engine, expire_on_commit=False))
        return await repository.backfill()
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True, help="Explicit migrated database URL")
    parser.add_argument("--apply", action="store_true", help="Required to write action records")
    parser.add_argument("--allow-non-test-database", action="store_true")
    args = parser.parse_args()
    if not args.apply:
        parser.error("Pass --apply to run the backfill.")
    try:
        url = checked_database_url(args.database_url, args.allow_non_test_database)
    except ValueError as error:
        parser.error(str(error))
    created, duplicates = asyncio.run(run(url))
    print(f"Action item backfill: created={created} existing={duplicates}")


if __name__ == "__main__":
    main()
