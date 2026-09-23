from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_models import Document, DocumentChunk
from meeting_copilot_backend.knowledge_schemas import SearchResult


class RetrievalService:
    def __init__(self, embeddings: EmbeddingService):
        self._embeddings = embeddings

    async def search(self, query: str, limit: int, session: AsyncSession) -> list[SearchResult]:
        vector = (await self._embeddings.embed_queries([query]))[0]
        distance = DocumentChunk.embedding.cosine_distance(vector)
        rows = await session.execute(
            select(DocumentChunk, Document.filename, distance.label("distance"))
            .join(Document)
            .where(Document.status == "ready")
            .order_by(distance, DocumentChunk.document_id, DocumentChunk.chunk_index)
            .limit(limit)
        )
        return [
            SearchResult(
                document_id=chunk.document_id,
                filename=name,
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section=chunk.section,
                text=chunk.text,
                similarity=1 - float(value),
            )
            for chunk, name, value in rows
        ]
