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



#DB backup:

cd /mnt/c/dev/meeting-copilot

mkdir -p backups

docker compose exec -T postgres \
  pg_dump \
  -U meeting_copilot \
  -d meeting_copilot \
  -Fc \
  > "backups/meeting_copilot_before_e5_$(date +%Y%m%d_%H%M%S).dump"




# kill backend

fuser -k 8765/tcp