import os
import subprocess
from pathlib import Path

import pytest

from meeting_copilot_backend.stt_terminology import CORE_GLOSSARY, core_hotwords

ROOT = Path(__file__).parents[2]
MEASURED_HOTWORDS = (
    "backend frontend access token refresh token Alembic pgvector FastAPI "
    "PostgreSQL Docker Compose Celery Redis MinIO"
)


def test_local_launcher_defaults_to_hybrid_and_sources_pilot_resolution() -> None:
    launcher = ROOT / "scripts" / "run-local.sh"
    contents = launcher.read_text()

    assert 'export VAD_PROVIDER="${VAD_PROVIDER:-hybrid}"' in contents
    assert "Streaming boundaries: WebRTC" in contents
    assert "Segment validation: Silero" in contents
    assert 'source "${script_dir}/local-stt-hotwords.sh"' in contents
    assert 'echo "  STT hotwords source: ${stt_hotwords_source}"' in contents
    assert contents.index('source "${script_dir}/local-stt-hotwords.sh"') > contents.index(
        'export STT_PROFILE="${STT_PROFILE:-cuda}"'
    )


def test_local_launcher_preserves_retrieval_strategy_override() -> None:
    contents = (ROOT / "scripts" / "run-local.sh").read_text()
    assert "  RETRIEVAL_QUERY_STRATEGY\n" in contents
    assert (
        'export RETRIEVAL_QUERY_STRATEGY="${RETRIEVAL_QUERY_STRATEGY-referential_previous}"'
        in contents
    )


def test_local_launcher_supports_opt_in_russian_cuda_profile() -> None:
    contents = (Path(__file__).parents[2] / "scripts" / "run-local.sh").read_text()

    assert 'export STT_PROFILE="${STT_PROFILE:-cuda}"' in contents
    assert contents.count('"${STT_PROFILE}" == "cuda_ru"') == 4
    assert 'stt_model="${STT_MODEL:-large-v3-turbo}"' in contents
    assert 'stt_language="${STT_LANGUAGE-ru}"' in contents
    assert 'echo "  STT hotwords source: ${stt_hotwords_source}"' in contents


def test_local_hq_glossary_matches_the_measured_benchmark() -> None:
    assert CORE_GLOSSARY == (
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
    assert core_hotwords() == MEASURED_HOTWORDS


@pytest.mark.parametrize(
    ("profile", "explicit", "expected", "source"),
    [
        ("cuda", None, MEASURED_HOTWORDS, "local-HQ default core glossary"),
        ("cuda_ru", None, MEASURED_HOTWORDS, "local-HQ default core glossary"),
        ("cpu", None, "<unset>", "none"),
        ("cuda", "custom phrase", "custom phrase", "explicit"),
        ("cuda_ru", "custom phrase", "custom phrase", "explicit"),
        ("cuda", "", "", "none (explicit empty)"),
        ("cuda_ru", "", "", "none (explicit empty)"),
    ],
)
def test_local_hotword_resolution_without_launching_services(
    profile: str, explicit: str | None, expected: str, source: str
) -> None:
    environment = os.environ.copy()
    environment["STT_PROFILE"] = profile
    environment["EXPECTED_HOTWORDS"] = MEASURED_HOTWORDS
    environment.pop("STT_HOTWORDS", None)
    if explicit is not None:
        environment["STT_HOTWORDS"] = explicit
    helper = ROOT / "scripts" / "local-stt-hotwords.sh"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; uv() { printf "%s\\n" "$EXPECTED_HOTWORDS"; }; '
            'source "$1"; printf "%s\\n%s\\n" "${STT_HOTWORDS-<unset>}" '
            '"$stt_hotwords_source"',
            "bash",
            str(helper),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.stdout.splitlines() == [expected, source]


def test_local_hotword_resolution_rejects_an_empty_core_value() -> None:
    environment = os.environ.copy()
    environment["STT_PROFILE"] = "cuda"
    environment.pop("STT_HOTWORDS", None)
    helper = ROOT / "scripts" / "local-stt-hotwords.sh"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; uv() { :; }; source "$1"',
            "bash",
            str(helper),
        ],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode != 0
    assert "resolved to an empty value" in result.stderr


def test_local_launcher_explicitly_defaults_to_cached_e5_without_reembedding() -> None:
    contents = (Path(__file__).parents[2] / "scripts" / "run-local.sh").read_text()
    assert (
        'export EMBEDDING_MODEL_ID="${EMBEDDING_MODEL_ID:-intfloat/multilingual-e5-small}"'
        in contents
    )
    assert "${HOME}/.meeting-copilot/models/multilingual-e5-small" in contents
    assert "meeting-copilot-kb-reembed" not in contents
