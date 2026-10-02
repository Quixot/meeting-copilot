# Meeting Copilot backend

The Python service for the Meeting Copilot development foundation.

source "$HOME/.venvs/meeting-copilot-backend/bin/activate"

source ~/.venvs/meeting-copilot-backend/bin/activate

uv run --active uvicorn meeting_copilot_backend.main:app \
  --app-dir src \
  --host 0.0.0.0 \
  --port 8765




cd /mnt/c/dev/meeting-copilot
./scripts/run-local.sh

C:\dev\meeting-copilot\scripts\run-desktop.cmd