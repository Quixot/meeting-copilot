import os
from urllib.parse import urlsplit


def migration_url(x_arguments: dict[str, str], fallback: str) -> str:
    return x_arguments.get("database_url") or os.getenv("DATABASE_URL") or fallback


def sanitized_target(url: str) -> str:
    parsed = urlsplit(url)
    return f"{parsed.hostname or 'unknown'}:{parsed.port or 'default'}{parsed.path}"
