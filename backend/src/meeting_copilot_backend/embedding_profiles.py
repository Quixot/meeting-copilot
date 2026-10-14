"""Explicit, shared query/passage policies; local paths do not define vector identity."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from meeting_copilot_backend.knowledge_config import KnowledgeConfig

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class EmbeddingProfile:
    model_id: str
    query_prefix: str
    document_prefix: str
    dimensions: int = 384
    normalize: bool = True
    local_path: Path | None = None
    local_only: bool = True

    @property
    def space_id(self) -> str:
        policy = {
            "model": self.model_id,
            "dimensions": self.dimensions,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "normalize": self.normalize,
        }
        return sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()


E5_PROFILE = EmbeddingProfile("intfloat/multilingual-e5-small", "query: ", "passage: ")
BGE_PROFILE = EmbeddingProfile("BAAI/bge-small-en-v1.5", BGE_QUERY_PREFIX, "")


def profile_from_config(config: KnowledgeConfig) -> EmbeddingProfile:
    profiles = {profile.model_id: profile for profile in (E5_PROFILE, BGE_PROFILE)}
    if config.embedding_model not in profiles:
        raise ValueError(f"Unsupported embedding model: {config.embedding_model}")
    profile = profiles[config.embedding_model]
    if config.embedding_dimensions != profile.dimensions:
        raise ValueError("Configured embedding dimensions do not match the model profile.")
    return replace(
        profile,
        local_path=config.embedding_model_path,
        local_only=config.embedding_model_local_only,
    )
