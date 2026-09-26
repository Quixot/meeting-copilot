# Meeting Copilot project rules

- Python owns business logic and future AI logic.
- Electron owns desktop and operating-system integration only.
- React owns presentation.
- The repository is located at `C:\dev\meeting-copilot` on Windows and is available at `/mnt/c/dev/meeting-copilot` in WSL2.
- Develop and run the Python backend in WSL2 Ubuntu. Python, uv, pytest, and Ruff commands run in WSL2.
- Keep the backend virtual environment on the native WSL/Linux filesystem (for example, `$HOME/.venvs/meeting-copilot-backend`), not under `/mnt/c`. The repository remains at `/mnt/c/dev/meeting-copilot`; set `UV_PROJECT_ENVIRONMENT` when running backend commands.
- Run the Electron desktop application natively on Windows. Use Windows Node.js and npm for `npm install`, `npm run dev`, Electron, and every desktop-related command.
- When working from WSL2, invoke Windows desktop commands explicitly through `powershell.exe` or `cmd.exe`; never use WSLg Electron to verify the desktop application.
- Keep Linux and Windows Electron dependencies separate. Do not share platform-specific `node_modules` between WSL2 and Windows.
- Prefer typed interfaces.
- Keep modules loosely coupled.
- Do not add dependencies without a concrete need.
- Do not implement future features prematurely.
- Keep the project suitable for a public GitHub portfolio repository.
- Tests and static checks should stay green.
