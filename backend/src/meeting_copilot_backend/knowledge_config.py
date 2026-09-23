import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KnowledgeConfig:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://meeting_copilot:meeting_copilot@127.0.0.1:5432/meeting_copilot",
    )
    storage_dir: Path = Path(os.getenv("KNOWLEDGE_STORAGE_DIR", "data/uploads"))
    max_upload_bytes: int = 20 * 1024 * 1024
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
