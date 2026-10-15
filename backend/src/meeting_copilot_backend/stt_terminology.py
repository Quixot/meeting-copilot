"""The fixed terminology glossary measured by the M14A EN/RU benchmark."""

CORE_GLOSSARY = (
    "backend",
    "frontend",
    "access token",
    "refresh token",
    "Alembic",
    "pgvector",
    "FastAPI",
    "PostgreSQL",
    "Docker Compose",
    "Celery",
    "Redis",
    "MinIO",
)


def core_hotwords() -> str:
    """Return the exact ordered faster-whisper hint measured in M14A."""
    return " ".join(CORE_GLOSSARY)
