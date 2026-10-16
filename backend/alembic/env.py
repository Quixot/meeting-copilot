import asyncio

from sqlalchemy import pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from meeting_copilot_backend import meeting_models  # noqa: F401 - registers history metadata
from meeting_copilot_backend.alembic_config import migration_url, sanitized_target
from meeting_copilot_backend.knowledge_models import Base

config = context.config
target_metadata = Base.metadata
url = migration_url(
    context.get_x_argument(as_dictionary=True), config.get_main_option("sqlalchemy.url")
)
print(f"Alembic target: {sanitized_target(url)}")


def run_migrations_offline() -> None:
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section)
    section["sqlalchemy.url"] = url
    engine = async_engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
