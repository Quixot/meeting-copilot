# Meeting Copilot

Meeting Copilot is a desktop application foundation for a future meeting-assistance product. This milestone establishes a Windows Electron frontend communicating with a Python FastAPI backend running in WSL2.

## Development status

This is the first development milestone, not a finished product. It contains only a backend health endpoint, a minimal WebSocket exchange, and a desktop connection-status screen.

## Prerequisites

- Windows with WSL2 localhost forwarding enabled
- Python 3.13 or newer in WSL2 (this project uses Python 3.13.9 through pyenv)
- [uv](https://docs.astral.sh/uv/) in WSL2
- Node.js and npm installed on Windows

## Windows and WSL2 development boundary

The repository remains at `C:\dev\meeting-copilot` and is accessed from WSL2 at `/mnt/c/dev/meeting-copilot`.

- Develop and execute the Python backend in WSL2 Ubuntu. Run Python, uv, pytest, and Ruff commands there.
- Run the Electron desktop application natively on Windows. Run `npm install`, `npm run dev`, Electron, and desktop checks with Windows Node.js and npm.
- Do not use WSLg Electron for desktop verification.
- Do not share platform-specific `node_modules` between Linux Electron and Windows Electron.

## Run the backend in WSL2

From the repository root in WSL2:

```bash
cd backend
uv sync --python 3.13 --group dev
uv run uvicorn meeting_copilot_backend.main:app --app-dir src --reload --host 0.0.0.0 --port 8765
```

Check the HTTP service at `http://127.0.0.1:8765/health`. The WebSocket endpoint is `ws://127.0.0.1:8765/ws`.

## Run the desktop app

From a Windows PowerShell terminal:

```powershell
cd C:\dev\meeting-copilot\desktop
npm install
npm run dev
```

If Codex is running in WSL2, invoke the native Windows environment explicitly:

```bash
powershell.exe -NoProfile -Command "Set-Location 'C:\dev\meeting-copilot\desktop'; npm install; npm run dev"
```

The desktop uses `http://127.0.0.1:8765` as its shared backend base URL by default; WebSocket connections derive `ws://127.0.0.1:8765/ws` from it and automatically displays either **Backend connected** or **Backend disconnected**.

If your Windows-to-WSL2 localhost forwarding is unavailable, provide a reachable backend address when starting Vite:

```powershell
$env:VITE_BACKEND_HTTP_URL = "http://<wsl-ip>:8765"
npm run dev
```

## Backend checks in WSL2

```bash
cd backend
uv run pytest
uv run ruff check .
```

## Desktop checks on Windows

```powershell
cd C:\dev\meeting-copilot\desktop
npm run typecheck
npm run build
```

From WSL2, run those commands with `powershell.exe` or `cmd.exe` so that Windows Node.js and npm are used.
