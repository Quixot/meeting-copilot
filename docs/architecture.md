# Architecture

## Current architecture

Meeting Copilot currently has two processes:

- `desktop/` is an Electron application with a React and TypeScript renderer built by Vite.
- `backend/` is a Python 3.13 FastAPI service managed by uv.

The desktop opens a minimal window and React renders the application UI. The renderer connects directly to the backend WebSocket at `ws://127.0.0.1:8000/ws` by default. The backend also provides `GET /health` for a simple HTTP connectivity check.

## Windows and WSL2 boundary

Development uses the same repository from two environments:

- Windows: `C:\dev\meeting-copilot`, where Electron is developed, executed, and verified with Windows Node.js and npm.
- WSL2 Ubuntu: `/mnt/c/dev/meeting-copilot`, where the Python backend is developed and run with Python, uv, pytest, and Ruff.

Windows normally forwards `localhost` traffic to WSL2. With that setting available, Electron on Windows reaches Uvicorn in WSL2 through `127.0.0.1:8000`. If localhost forwarding is disabled or a different host is needed, set `VITE_BACKEND_WS_URL` before starting the desktop application.

When a development agent is operating from WSL2, it must launch or test the desktop through `powershell.exe` or `cmd.exe` so Windows Node.js, npm, and Electron are used. WSLg Electron is not a valid desktop verification path. Linux and Windows Electron dependencies must remain separate; platform-specific `node_modules` cannot be shared between the two environments.

## Responsibilities

- Python owns business logic and future AI-related work.
- Electron is the small desktop and operating-system integration shell.
- React owns presentation and backend connection status.

No business logic belongs in Electron for this milestone.

## Future extension points

Future milestones may add domain services to the Python backend and additional presentation components to React. The current HTTP and WebSocket boundary provides a stable place for those capabilities without prescribing their implementation today.
