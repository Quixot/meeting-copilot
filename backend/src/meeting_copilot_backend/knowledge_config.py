import os
from dataclasses import dataclass, field
from pathlib import Path


def _environment_flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().casefold() in {"1", "true", "yes", "on"}


def _optional_path(name: str) -> Path | None:
    value = os.getenv(name, "").strip()
    return Path(value).expanduser() if value else None


@dataclass(frozen=True)
class KnowledgeConfig:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://meeting_copilot:meeting_copilot@127.0.0.1:5432/meeting_copilot",
    )
    storage_dir: Path = Path(os.getenv("KNOWLEDGE_STORAGE_DIR", "data/uploads"))
    max_upload_bytes: int = 20 * 1024 * 1024
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_ID", "intfloat/multilingual-e5-small")
    )
    embedding_model_path: Path | None = field(
        default_factory=lambda: _optional_path("EMBEDDING_MODEL_PATH")
    )
    embedding_model_local_only: bool = field(
        default_factory=lambda: _environment_flag("EMBEDDING_MODEL_LOCAL_ONLY", True)
    )
    embedding_warmup_on_startup: bool = _environment_flag("EMBEDDING_WARMUP_ON_STARTUP")
    embedding_dimensions: int = 384
