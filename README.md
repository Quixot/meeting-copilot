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

Keep the repository on `/mnt/c/dev/meeting-copilot`, but keep the backend virtual environment on the native WSL/Linux filesystem. This avoids the large WSL filesystem cost of importing Python packages from `/mnt/c`.

From the repository root in WSL2, create or update the native environment:

```bash
cd backend
pyenv shell 3.13.9
UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend" \
  uv sync --frozen --python "$(pyenv which python)"
```

Set the same environment location for backend commands in each shell:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
uv run python -c "import sys; print(sys.version); print(sys.executable)"
uv run uvicorn meeting_copilot_backend.main:app --app-dir src --reload --host 0.0.0.0 --port 8765
```

This does not delete or modify an existing project-local `.venv`; it simply directs new `uv` operations to the native WSL filesystem.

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

## Local embedding model setup

Knowledge Base embeddings use `BAAI/bge-small-en-v1.5`. By default the backend resolves this model by ID on first use. To make normal backend operation independent of Hugging Face/network access, download a self-contained local copy once from WSL2:

```bash
cd backend
uv run meeting-copilot-models download \
  --destination ~/.meeting-copilot/models/bge-small-en-v1.5
```

For local desktop development, start the backend with the local model only and optional background warmup enabled:

```bash
export EMBEDDING_MODEL_PATH=~/.meeting-copilot/models/bge-small-en-v1.5
export EMBEDDING_MODEL_LOCAL_ONLY=true
export EMBEDDING_WARMUP_ON_STARTUP=true
uv run uvicorn meeting_copilot_backend.main:app --app-dir src --reload --host 0.0.0.0 --port 8765
```

Warmup is disabled by default. When enabled, FastAPI begins serving immediately while the existing embedding singleton loads in a background task; the first Knowledge Base request reuses it. A warmup failure is logged but does not stop the backend.

The model download runs separately from PostgreSQL, FastAPI, and Electron. Model weights are local runtime data and are not committed to Git.

To identify a slow fresh local load without relying on backend logging, run this
from `backend/`. The command uses the supplied local filesystem path directly
and never resolves a Hugging Face model ID:

```bash
HF_HUB_OFFLINE=1 uv run meeting-copilot-models diagnose \
  --model-path ~/.meeting-copilot/models/bge-small-en-v1.5
```

It reports import, construction, and first/second-encode timings separately.

## Desktop checks on Windows

```powershell
cd C:\dev\meeting-copilot\desktop
npm run typecheck
npm run build
```

From WSL2, run those commands with `powershell.exe` or `cmd.exe` so that Windows Node.js and npm are used.

## Skills

Knowledge Base documents are factual retrieval sources. Skills are reusable Markdown behavioral guidance for suggestions; they are never embedded, chunked, or searched. Upload `.md` files through `/api/skills` using optional YAML front matter (`name`, `description`, and `version`); without front matter the filename stem becomes the name.

Select at most three Skills before a meeting starts. Their instructions are snapshotted once for the shared microphone/system meeting session, so deleting a reusable Skill later does not alter a running meeting. Live Skill switching is intentionally deferred. Skills are lower-priority guidance and cannot override application grounding, schema, silence, or output-validation rules. See `examples/skills/` for concise examples.


## Transcript quality boundary

Live Transcript shows the raw text produced by speech-to-text. Before text reaches meeting retrieval or local suggestion generation, the backend applies a small deterministic Transcript Quality Gate. It conservatively keeps clearly empty, filler-only, and pathologically repetitive transcripts out of reasoning history while leaving the raw UI transcript intact.

The gate does not use an LLM, embeddings, or a database. Faster-whisper diagnostic values are logged for later measurement but are not hard rejection thresholds yet. A later STT-quality milestone can evaluate Whisper/VAD changes using that evidence.


## Local STT benchmark

Milestone 11A provides reproducible benchmark infrastructure for the current STT path. It does not download, install, or select a new Whisper model.

Keep real recordings local under backend/data/stt_benchmark/audio/ and create backend/data/stt_benchmark/manifest.jsonl from the committed manifest.example.jsonl. Use mono, 16 kHz, 16-bit PCM WAV files. Aim for a representative 30-50 samples across clean microphone audio, technical phrases, short utterances, system audio, filler, silence/noise, and known hallucination-triggering conditions. Voice recordings and generated JSON reports can contain sensitive meeting content and are ignored by Git; use recordings only with deliberate consent.

Validate a local corpus without loading Whisper:

```bash
cd backend
uv run meeting-copilot-stt-benchmark run \
  --manifest data/stt_benchmark/manifest.jsonl \
  --output data/stt_benchmark/results/base-en-cpu-int8.json \
  --dry-run
```

When ready to capture the current baseline manually, run the same command without --dry-run. The report records explicit model/decoding settings, raw and normalized hypotheses, WER/CER for speech, technical-term recall, silence/noise hallucinations, TranscriptQualityGate metrics, and timing/RTF. It refuses to overwrite an existing result unless --overwrite is supplied.

### Model and GPU comparison

Milestone 11B adds experiment tooling only. Live meetings remain on `base.en`, CPU, and INT8 until the evidence is reviewed. Before downloading or running a GPU candidate, inspect the CTranslate2 runtime without loading Whisper:

```bash
cd backend
uv run meeting-copilot-stt-benchmark gpu-check
```

Proceed only if the output reports a CUDA device and `int8_float16` support. `base.en` on CUDA with `int8_float16` is the device/compute control; `small.en`, `distil-large-v3.5`, and `large-v3-turbo` are candidate models. Every run must retain English, beam size one, `condition_on_previous_text=false`, and `vad_filter=false`.

Run models manually only after their cache is populated: a first named-model invocation can download files, so rerun it before treating timing as clean inference data. Example commands:

```bash
uv run meeting-copilot-stt-benchmark run --manifest data/stt_benchmark/manifest.jsonl --output data/stt_benchmark/results/base-en-cuda-int8-float16.json --model base.en --device cuda --compute-type int8_float16
uv run meeting-copilot-stt-benchmark run --manifest data/stt_benchmark/manifest.jsonl --output data/stt_benchmark/results/small-en-cuda-int8-float16.json --model small.en --device cuda --compute-type int8_float16
uv run meeting-copilot-stt-benchmark run --manifest data/stt_benchmark/manifest.jsonl --output data/stt_benchmark/results/distil-large-v3.5-cuda-int8-float16.json --model distil-large-v3.5 --device cuda --compute-type int8_float16
uv run meeting-copilot-stt-benchmark run --manifest data/stt_benchmark/manifest.jsonl --output data/stt_benchmark/results/large-v3-turbo-cuda-int8-float16.json --model large-v3-turbo --device cuda --compute-type int8_float16
```

Compare saved reports without loading Whisper:

```bash
uv run meeting-copilot-stt-benchmark compare \
  data/stt_benchmark/results/base-en-cpu-int8.json \
  data/stt_benchmark/results/base-en-cuda-int8-float16.json \
  data/stt_benchmark/results/small-en-cuda-int8-float16.json \
  data/stt_benchmark/results/distil-large-v3.5-cuda-int8-float16.json \
  data/stt_benchmark/results/large-v3-turbo-cuda-int8-float16.json
```

Comparison validates corpus sample IDs and fixed decoding settings, then reports separate metric deltas, category WER/CER, per-sample changes, technical-term changes, and raw noise hypotheses with Quality Gate decisions. It intentionally has no composite score or automatic winner.

### VAD and silence-handling comparison

Milestone 11C compares the current production WebRTC VAD state machine against the CPU-only Silero VAD bundled with `faster-whisper`. It does not change the live detector, enable Whisper `vad_filter`, or run STT. The WebRTC adapter preserves mode 3, 20 ms frames, 200 ms pre-roll, 160 ms confirmation, and 300 ms silence hangover. Silero uses one explicit initial configuration: threshold `0.5`, minimum speech `160 ms`, minimum silence `300 ms`, and `100 ms` padding. These algorithms have different padding semantics and are not treated as parameter-identical.

Run the local corpus manually:

```bash
cd backend
uv run meeting-copilot-stt-benchmark vad-compare \
  --manifest data/stt_benchmark/manifest.jsonl \
  --output data/stt_benchmark/results/vad-comparison.json
```

The report measures clip-level detection only: `expected_speech=true` means a clip contains audible speech and should yield at least one segment, while `false` means it should yield none. The corpus has no annotated speech boundaries, so segment timing is descriptive rather than onset/offset accuracy. Review speech recall, noise rejection, false-positive noise clips, false-negative speech clips, per-category short/filler misses, segment duration, and VAD processing RTF separately. VAD, Whisper `no_speech_prob`, and TranscriptQualityGate remain separate layers; no threshold is activated from this experiment.

Existing STT result JSON can be inspected without loading Whisper to compare recorded `no_speech_prob` ranges for speech and noise clips:

```bash
uv run meeting-copilot-stt-benchmark no-speech-analysis \
  data/stt_benchmark/results/base-en-cpu-int8.json
```
