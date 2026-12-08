#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd "${script_dir}/.." && pwd)"
backend_dir="${repository_root}/backend"

if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: ./scripts/run-local.sh

Prerequisites you start manually: Docker Desktop, LM Studio with its API server
enabled, and openai/gpt-oss-20b loaded. The launcher starts project containers,
checks LM Studio/CUDA, and starts the WSL backend. Electron remains a native
Windows command: scripts\run-desktop.cmd.

Precedence: exported environment > trusted .env.local > launcher defaults.
Useful overrides: DATABASE_URL, SUGGESTION_BASE_URL, SUGGESTION_MODEL,
SUGGESTION_TIMEOUT_SECONDS, STT_PROFILE, VAD_PROVIDER, STT_HOTWORDS,
KB_DELETE_ALL_TOKEN,
STT_WARMUP_ON_STARTUP, UV_PROJECT_ENVIRONMENT, RELEVANCE_ENABLED,
RELEVANCE_MODEL_ID, RELEVANCE_MODEL_PATH, RELEVANCE_THRESHOLD,
  RELEVANCE_CANDIDATE_K, RELEVANCE_MAX_CONTEXT, and RETRIEVAL_QUERY_STRATEGY.
Speech trace opt-in: SPEECH_BENCHMARK_TRACE and SPEECH_BENCHMARK_METADATA_FILE.
EOF
  exit 0
fi

config_keys=(
  UV_PROJECT_ENVIRONMENT DATABASE_URL KB_DELETE_ALL_TOKEN SUGGESTION_PROVIDER SUGGESTION_BASE_URL
  SUGGESTION_MODEL SUGGESTION_API_KEY SUGGESTION_TIMEOUT_SECONDS STT_PROFILE
  STT_WARMUP_ON_STARTUP STT_MODEL STT_DEVICE STT_COMPUTE_TYPE STT_LANGUAGE
  STT_BEAM_SIZE STT_HOTWORDS VAD_PROVIDER
  SPEECH_BENCHMARK_TRACE SPEECH_BENCHMARK_METADATA_FILE
  EMBEDDING_MODEL_ID EMBEDDING_MODEL_PATH EMBEDDING_MODEL_LOCAL_ONLY
  EMBEDDING_WARMUP_ON_STARTUP
  RELEVANCE_ENABLED RELEVANCE_MODEL_ID RELEVANCE_MODEL_PATH RELEVANCE_MODEL_LOCAL_ONLY
  RELEVANCE_DEVICE RELEVANCE_THRESHOLD RELEVANCE_CANDIDATE_K RELEVANCE_MAX_CONTEXT
  RETRIEVAL_QUERY_STRATEGY
)
declare -A exported_values=()
for key in "${config_keys[@]}"; do
  if [[ -v "${key}" ]]; then
    exported_values["${key}"]="${!key}"
  fi
done

if [[ -f "${repository_root}/.env.local" ]]; then
  # Trusted developer-local shell configuration; exported values are restored below.
  set -a
  source "${repository_root}/.env.local"
  set +a
fi
for key in "${!exported_values[@]}"; do
  printf -v "${key}" '%s' "${exported_values[${key}]}"
  export "${key}"
done

expected_python="$(tr -d '[:space:]' < "${repository_root}/.python-version")"
if [[ -z "${expected_python}" ]]; then
  echo "The repository .python-version file is empty." >&2
  exit 1
fi

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${HOME}/.venvs/meeting-copilot-backend}"
if [[ ! -d "${UV_PROJECT_ENVIRONMENT}" ]]; then
  echo "Backend venv is missing: ${UV_PROJECT_ENVIRONMENT}" >&2
  echo "Create it once with Python ${expected_python}, then run: uv sync --extra gpu" >&2
  exit 1
fi

cd "${backend_dir}"
actual_python="$(uv run python --version | awk '{print $2}')"
if [[ "${actual_python}" != "${expected_python}" ]]; then
  echo "Backend venv Python mismatch: expected ${expected_python}, got ${actual_python}." >&2
  echo "Recreate ${UV_PROJECT_ENVIRONMENT} with Python ${expected_python}; do not run local startup until it matches." >&2
  exit 1
fi

export DATABASE_URL="${DATABASE_URL:-postgresql+asyncpg://meeting_copilot:meeting_copilot@127.0.0.1:5432/meeting_copilot}"
if [[ "${DATABASE_URL}" == *"_test"* ]]; then
  echo "Refusing to start normal development backend with a test database URL." >&2
  exit 1
fi
export SUGGESTION_PROVIDER="${SUGGESTION_PROVIDER:-openai_compatible}"
export SUGGESTION_MODEL="${SUGGESTION_MODEL:-openai/gpt-oss-20b}"
export SUGGESTION_API_KEY="${SUGGESTION_API_KEY:-lm-studio}"
export SUGGESTION_TIMEOUT_SECONDS="${SUGGESTION_TIMEOUT_SECONDS:-20}"
export STT_PROFILE="${STT_PROFILE:-cuda}"
source "${script_dir}/local-stt-hotwords.sh"
export STT_WARMUP_ON_STARTUP="${STT_WARMUP_ON_STARTUP:-true}"
export VAD_PROVIDER="${VAD_PROVIDER:-hybrid}"
export EMBEDDING_MODEL_ID="${EMBEDDING_MODEL_ID:-intfloat/multilingual-e5-small}"
if [[ ! -v EMBEDDING_MODEL_PATH && "${EMBEDDING_MODEL_ID}" == "intfloat/multilingual-e5-small" ]]; then
  export EMBEDDING_MODEL_PATH="${HOME}/.meeting-copilot/models/multilingual-e5-small"
fi
export EMBEDDING_MODEL_LOCAL_ONLY="${EMBEDDING_MODEL_LOCAL_ONLY:-true}"
export RELEVANCE_ENABLED="${RELEVANCE_ENABLED:-true}"
export RELEVANCE_MODEL_ID="${RELEVANCE_MODEL_ID:-BAAI/bge-reranker-v2-m3}"
export RELEVANCE_MODEL_PATH="${RELEVANCE_MODEL_PATH-${HOME}/.meeting-copilot/models/bge-reranker-v2-m3}"
export RELEVANCE_MODEL_LOCAL_ONLY="${RELEVANCE_MODEL_LOCAL_ONLY:-true}"
export RELEVANCE_DEVICE="${RELEVANCE_DEVICE:-cpu}"
export RELEVANCE_THRESHOLD="${RELEVANCE_THRESHOLD:--1.8}"
export RELEVANCE_CANDIDATE_K="${RELEVANCE_CANDIDATE_K:-5}"
export RELEVANCE_MAX_CONTEXT="${RELEVANCE_MAX_CONTEXT:-3}"
export RETRIEVAL_QUERY_STRATEGY="${RETRIEVAL_QUERY_STRATEGY-referential_previous}"

if [[ -z "${SUGGESTION_BASE_URL:-}" ]]; then
  lm_studio_host="$(ip route | awk '/default/ {print $3; exit}')"
  if [[ -z "${lm_studio_host}" ]]; then
    echo "Could not determine the WSL default gateway for LM Studio." >&2
    exit 1
  fi
  export SUGGESTION_BASE_URL="http://${lm_studio_host}:1234/v1"
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker is not available. Start Docker Desktop and retry." >&2
  exit 1
fi
echo "Starting Meeting Copilot containers..."
docker compose -f "${repository_root}/docker-compose.yml" up -d

models_json="$(curl --fail --silent --show-error --connect-timeout 3 --max-time 5 "${SUGGESTION_BASE_URL}/models")" || {
  echo "LM Studio API is not reachable at ${SUGGESTION_BASE_URL}." >&2
  echo "Start LM Studio, enable its API server / Serve on Local Network, and retry." >&2
  exit 1
}
if ! printf '%s' "${models_json}" | uv run python -c '
import json
import sys

target = sys.argv[1]
payload = json.load(sys.stdin)
models = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
if target not in models:
    raise SystemExit("Available models: " + ", ".join(str(model) for model in models))
' "${SUGGESTION_MODEL}"; then
  echo "LM Studio is reachable but model ${SUGGESTION_MODEL} is not available." >&2
  exit 1
fi

if [[ "${STT_PROFILE}" == "cuda" || "${STT_PROFILE}" == "cuda_ru" ]]; then
  gpu_output="$(uv run meeting-copilot-stt-benchmark gpu-check)"
  printf '%s\n' "${gpu_output}"
  if grep -qE 'CUDA unavailable|CUDA device count: 0' <<<"${gpu_output}"; then
    echo "CUDA STT preflight failed; fix the CTranslate2/CUDA runtime and retry." >&2
    exit 1
  fi
elif [[ "${STT_PROFILE}" != "cpu" ]]; then
  echo "Unsupported STT_PROFILE: ${STT_PROFILE}. Use cpu, cuda, or cuda_ru." >&2
  exit 1
fi

if [[ "${STT_PROFILE}" == "cuda" ]]; then
  stt_model="${STT_MODEL:-distil-large-v3.5}"
elif [[ "${STT_PROFILE}" == "cuda_ru" ]]; then
  stt_model="${STT_MODEL:-large-v3-turbo}"
else
  stt_model="${STT_MODEL:-base.en}"
fi
stt_language="${STT_LANGUAGE-en}"
if [[ "${STT_PROFILE}" == "cuda_ru" ]]; then
  stt_language="${STT_LANGUAGE-ru}"
fi

echo "Meeting Copilot local environment"
echo "  Python: ${actual_python}"
echo "  Backend venv: ${UV_PROJECT_ENVIRONMENT}"
echo "  Database: configured"
echo "  Embedding model: ${EMBEDDING_MODEL_ID}"
echo "  Embedding source: ${EMBEDDING_MODEL_PATH:-model-id/cache}"
echo "  Relevance: ${RELEVANCE_ENABLED} model=${RELEVANCE_MODEL_ID} device=${RELEVANCE_DEVICE}"
echo "  Relevance threshold: ${RELEVANCE_THRESHOLD} candidates=${RELEVANCE_CANDIDATE_K} max_context=${RELEVANCE_MAX_CONTEXT}"
echo "  Retrieval query strategy: ${RETRIEVAL_QUERY_STRATEGY}"
echo "  Suggestion provider: ${SUGGESTION_PROVIDER}"
echo "  LM Studio: ${SUGGESTION_BASE_URL}"
echo "  Suggestion model: ${SUGGESTION_MODEL}"
echo "  STT profile: ${STT_PROFILE}"
echo "  STT model: ${stt_model}"
echo "  STT language: ${stt_language:-auto (explicit override)}"
echo "  STT hotwords source: ${stt_hotwords_source}"
echo "  STT warmup: ${STT_WARMUP_ON_STARTUP}"
echo "  VAD provider: ${VAD_PROVIDER}"
if [[ "${VAD_PROVIDER}" == "hybrid" ]]; then
  echo "  Streaming boundaries: WebRTC"
  echo "  Segment validation: Silero"
fi

if [[ "${STT_PROFILE}" == "cuda" || "${STT_PROFILE}" == "cuda_ru" ]]; then
  exec "${backend_dir}/scripts/run-backend-gpu.sh"
fi
exec uv run uvicorn meeting_copilot_backend.main:app --app-dir src --host 0.0.0.0 --port 8765
