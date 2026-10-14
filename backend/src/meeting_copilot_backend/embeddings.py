import asyncio
import logging
import math
from time import perf_counter
from typing import Protocol

from meeting_copilot_backend.embedding_profiles import (
    BGE_QUERY_PREFIX,
    EmbeddingProfile,
    profile_from_config,
)
from meeting_copilot_backend.knowledge_config import KnowledgeConfig

# Retained for the historical BGE benchmark, not the selected production policy.
QUERY_PREFIX = BGE_QUERY_PREFIX
logger = logging.getLogger("meeting_copilot_backend.embeddings")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, config: KnowledgeConfig = KnowledgeConfig()) -> None:
        self._config = config
        self.profile = profile_from_config(config)
        self._model: object | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        embeddings = model.encode(
            texts, normalize_embeddings=self.profile.normalize, batch_size=32, prompt=""
        )
        return embeddings.tolist()

    def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model

        resolve_started_at = perf_counter()
        model_path, source, local_files_only = self._model_location()
        resolve_ms = round((perf_counter() - resolve_started_at) * 1000)

        from sentence_transformers import SentenceTransformer

        logger.info(
            "Embedding model loading model=%s dimensions=%s source=%s path=%s "
            "query_prefix=%r document_prefix=%r normalize=%s",
            self.profile.model_id,
            self.profile.dimensions,
            source,
            model_path,
            self.profile.query_prefix,
            self.profile.document_prefix,
            self.profile.normalize,
        )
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
        model.encode(
            [self.profile.document_prefix],
            normalize_embeddings=self.profile.normalize,
            batch_size=1,
            prompt="",
        )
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
    def __init__(self, embedder: Embedder, profile: EmbeddingProfile | None = None) -> None:
        self._embedder = embedder
        adapter_profile = getattr(embedder, "profile", None)
        if profile and adapter_profile and profile.space_id != adapter_profile.space_id:
            raise ValueError("Embedding adapter and service profiles must describe the same space.")
        self.profile = profile or adapter_profile or profile_from_config(KnowledgeConfig())
        self._lock = asyncio.Lock()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Compatibility entry point: unformatted document texts, never queries."""
        return await self.embed_documents(texts)

    async def _embed_formatted(self, texts: list[str]) -> list[list[float]]:
        async with self._lock:
            vectors = await asyncio.to_thread(self._embedder.embed, texts)
        if len(vectors) != len(texts) or any(
            len(vector) != self.profile.dimensions
            or not all(math.isfinite(value) for value in vector)
            or not any(vector)
            for vector in vectors
        ):
            raise ValueError(
                f"Invalid embeddings: expected {self.profile.dimensions} finite dimensions."
            )
        return vectors

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed_formatted([self.profile.document_prefix + text for text in texts])

    async def warmup(self) -> None:
        """Initialize the shared embedder through the normal locked load path."""
        await self.embed([""])

    async def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return await self._embed_formatted([self.profile.query_prefix + query for query in queries])
