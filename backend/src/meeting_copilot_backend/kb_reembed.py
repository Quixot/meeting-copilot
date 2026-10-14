"""Explicit, all-or-nothing KB vector replacement; never called at startup."""

import argparse
import asyncio
from collections.abc import Callable

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from meeting_copilot_backend.embeddings import EmbeddingService, SentenceTransformerEmbedder
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk
from meeting_copilot_backend.vector_space import vector_metadata


async def reembed_chunks(
    session: AsyncSession,
    embeddings: EmbeddingService,
    *,
    batch_size: int = 32,
    progress: Callable[[str], None] = print,
) -> dict[str, object]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if session.in_transaction():
        raise ValueError("Re-embedding requires a fresh session with no active transaction.")
    profile = embeddings.profile
    async with session.begin():
        # Block reads and writes during replacement. This also waits for transactions that
        # already passed the vector-space check, preventing check/search races.
        await session.execute(text("LOCK TABLE document_chunks IN ACCESS EXCLUSIVE MODE"))
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk).order_by(
                        DocumentChunk.document_id, DocumentChunk.chunk_index
                    )
                )
            ).all()
        )
        document_count = await session.scalar(select(func.count()).select_from(Document))
        progress(
            f"Re-embedding documents={document_count} chunks={len(chunks)} "
            f"model={profile.model_id} dimensions={profile.dimensions}"
        )
        vectors = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors.extend(await embeddings.embed_documents([chunk.text for chunk in batch]))
            progress(f"Computed {len(vectors)}/{len(chunks)} chunk vectors (not committed)")
        # No vector assignments/UPDATEs occur until every batch has passed validation.
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector
            chunk.metadata_ = {**chunk.metadata_, **vector_metadata(profile)}
        await session.flush()
    progress("Committed all vectors and vector-space tags atomically.")
    return {
        "documents": document_count,
        "chunks": len(chunks),
        "model": profile.model_id,
        "dimensions": profile.dimensions,
    }


async def run(batch_size: int) -> None:
    config = KnowledgeConfig()
    embeddings = EmbeddingService(SentenceTransformerEmbedder(config))
    engine = create_async_engine(config.database_url)
    try:
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as session:
            await reembed_chunks(session, embeddings, batch_size=batch_size)
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm",
        action="store_true",
        required=True,
        help="Confirm backend is stopped and all KB vectors should be replaced.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    asyncio.run(run(args.batch_size))


if __name__ == "__main__":
    main()
