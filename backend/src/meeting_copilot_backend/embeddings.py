import asyncio
import logging
from time import perf_counter
from typing import Protocol

from meeting_copilot_backend.knowledge_config import KnowledgeConfig

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
logger = logging.getLogger("meeting_copilot_backend.embeddings")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, config: KnowledgeConfig = KnowledgeConfig()) -> None:
        self._config = config
        self._model: object | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32)
        return embeddings.tolist()

    def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model

        resolve_started_at = perf_counter()
        model_path, source, local_files_only = self._model_location()
        resolve_ms = round((perf_counter() - resolve_started_at) * 1000)

        from sentence_transformers import SentenceTransformer

        logger.info("Embedding model loading source=%s model=%s", source, model_path)
        load_started_at = perf_counter()
        try:
            model = SentenceTransformer(model_path, local_files_only=local_files_only)
        except OSError as error:
            if local_files_only:
                raise RuntimeError(
                    "Embedding model could not be loaded locally. Configure a complete "
                    "EMBEDDING_MODEL_PATH or run meeting-copilot-models download."
                ) from error
            raise
        load_ms = round((perf_counter() - load_started_at) * 1000)

        warmup_started_at = perf_counter()
        model.encode([""], normalize_embeddings=True, batch_size=1)
        warmup_ms = round((perf_counter() - warmup_started_at) * 1000)
        self._model = model
        logger.info(
            "Embedding model ready source=%s model=%s resolve_ms=%s load_ms=%s warmup_ms=%s",
            source,
            model_path,
            resolve_ms,
            load_ms,
            warmup_ms,
        )
        return model

    def _model_location(self) -> tuple[str, str, bool]:
        if self._config.embedding_model_path is not None:
            path = self._config.embedding_model_path
            if not path.is_dir():
                raise FileNotFoundError(
                    f"Configured embedding model directory does not exist: {path}"
                )
            return str(path), "local", True
        if self._config.embedding_model_local_only:
            return self._config.embedding_model, "local-cache", True
        return self._config.embedding_model, "huggingface", False


class EmbeddingService:
    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._lock = asyncio.Lock()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with self._lock:
            return await asyncio.to_thread(self._embedder.embed, texts)

    async def warmup(self) -> None:
        """Initialize the shared embedder through the normal locked load path."""
        await self.embed([""])

    async def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return await self.embed([QUERY_PREFIX + query for query in queries])
