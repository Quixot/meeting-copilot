import asyncio
from typing import Protocol

from meeting_copilot_backend.knowledge_config import KnowledgeConfig

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, config: KnowledgeConfig = KnowledgeConfig()) -> None:
        self._config = config
        self._model: object | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._config.embedding_model)
        embeddings = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
        return embeddings.tolist()


class EmbeddingService:
    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._lock = asyncio.Lock()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with self._lock:
            return await asyncio.to_thread(self._embedder.embed, texts)

    async def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return await self.embed([QUERY_PREFIX + query for query in queries])
