#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: STT_PROFILE=cuda STT_WARMUP_ON_STARTUP=true ./scripts/run-backend-gpu.sh [uvicorn options]
       STT_PROFILE=cuda ./scripts/run-backend-gpu.sh -- <uv command and arguments>

Discovers optional nvidia-cublas-cu12 and nvidia-cudnn-cu12 library directories,
then starts the normal backend command. With --, it runs the supplied uv command
in the same CUDA runtime environment. Install dependencies first with: uv sync --extra gpu
EOF
  exit 0
fi

library_dirs="$(uv run python -c '
from importlib import import_module
from pathlib import Path


def locate_library_directory(package_name, expected_library):
    package = import_module(package_name)
    package_paths = getattr(package, "__path__", None)
    if package_paths is None:
        raise SystemExit(f"GPU runtime discovery failed: {package_name} is not a package.")
    roots = [Path(path) for path in package_paths]
    if not roots:
        raise SystemExit(f"GPU runtime discovery failed: {package_name} has no package roots.")
    for root in roots:
        library_directory = root / "lib"
        if library_directory.is_dir() and (library_directory / expected_library).is_file():
            return library_directory
    searched = ", ".join(str(root / "lib") for root in roots)
    raise SystemExit(
        f"GPU runtime discovery failed: {expected_library} was not found for "
        f"{package_name}. Searched: {searched}"
    )


print(locate_library_directory("nvidia.cublas", "libcublas.so.12"))
print(locate_library_directory("nvidia.cudnn", "libcudnn.so.9"))
')"

export LD_LIBRARY_PATH="${library_dirs//$'\n'/:}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if [[ "${1:-}" == "--" ]]; then
  shift
  if [[ "$#" -eq 0 ]]; then
    echo "Expected a command after --." >&2
    exit 2
  fi
  exec uv run "$@"
fi
exec uv run uvicorn meeting_copilot_backend.main:app \
  --app-dir src \
  --reload \
  --host 0.0.0.0 \
  --port 8765 \
  "$@"
