from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from meeting_copilot_backend.knowledge_config import KnowledgeConfig

config = KnowledgeConfig()
engine = create_async_engine(config.database_url)
sessions = async_sessionmaker(engine, expire_on_commit=False)


async def get_session():
    async with sessions() as session:
        yield session


async def enable_vector_extension() -> None:
    async with engine.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
