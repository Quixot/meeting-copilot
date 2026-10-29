# Meeting Copilot

The offline Russian STT experiment is documented in [Russian STT baseline](docs/russian_stt_baseline.md), including corpus preparation, validation and the manual CUDA run.

Meeting Copilot is a Windows desktop meeting-assistance prototype with an Electron/React frontend and a Python FastAPI backend running in WSL2. The current local stack captures microphone and system audio, performs local STT, retrieves grounded Knowledge Base context, applies a multilingual relevance gate, and generates live suggestions through a provider-neutral LLM layer.

## Development status

The project has progressed from an audio/STT prototype into a local meeting-assistance system with durable post-meeting state. The current implementation includes independent microphone/system capture, WebRTC + Silero hybrid VAD, CUDA STT profiles for English and Russian, a deterministic Transcript Quality Gate, PostgreSQL/pgvector Knowledge Base retrieval with multilingual E5 embeddings and BGE relevance filtering, optional guarded semantic transcript repair with visible provenance, selective retrieval-query history, Skills, grounded live Suggestions with idempotent lifecycle handling and multi-source evidence, structured post-meeting artifacts, persistent Meeting History, PostgreSQL full-text meeting search, and a persistent cross-meeting Action Items workflow derived from validated meeting artifacts.

The project is still a development/portfolio prototype rather than a finished product. Recent milestones deliberately separate candidate retrieval, relevance, query-context policy, transcript repair, suggestion state, evidence attribution, durable meeting data, and search. Semantic meeting-search experiments produced strong candidate ranking but did not meet abstention/relevance guardrails, so production Meeting History search remains the simpler PostgreSQL lexical implementation.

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

## One-command local startup

`scripts/run-local.sh` starts the full local backend development environment from WSL2. It deliberately does not start Docker Desktop or LM Studio: those are external desktop applications whose lifecycle remains under your control.

### One-time setup

Create the backend virtual environment on the native WSL filesystem with the Python version pinned in the repository root, then install the optional GPU dependencies once:

```bash
cd /mnt/c/dev/meeting-copilot
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
pyenv shell "$(tr -d '[:space:]' < .python-version)"
uv venv --python "$(pyenv which python)" "$UV_PROJECT_ENVIRONMENT"
(cd backend && uv sync --extra gpu)
cp .env.local.example .env.local
```

`.env.local` is a trusted, shell-compatible local configuration file sourced by the launcher. It is ignored by Git. Configuration precedence is: already exported environment variables, then `.env.local`, then launcher defaults. Do not add secrets or a dynamic WSL gateway IP to the tracked example file.

The launcher never runs `uv sync`, creates a virtual environment, resets a database, or runs Alembic migrations. Run migrations separately when needed:

```bash
cd backend
uv run alembic upgrade head
```

### After a reboot

1. Start Docker Desktop.
2. Start LM Studio, load `openai/gpt-oss-20b`, and enable its API server / Serve on Local Network.
3. In WSL2, run:

   ```bash
   cd /mnt/c/dev/meeting-copilot
   ./scripts/run-local.sh
   ```

The launcher verifies Docker, starts the existing project containers with `docker compose up -d`, checks Python `3.13.9`, derives the current WSL gateway only when `SUGGESTION_BASE_URL` is unset, verifies the LM Studio model, and runs the CUDA preflight for the default `STT_PROFILE=cuda`. It then delegates GPU startup to `backend/scripts/run-backend-gpu.sh`. Set `STT_PROFILE=cpu` to skip the CUDA preflight and run the normal backend command.

The local-launcher defaults are `SUGGESTION_PROVIDER=openai_compatible`, `SUGGESTION_MODEL=openai/gpt-oss-20b`, `SUGGESTION_TIMEOUT_SECONDS=20`, `STT_PROFILE=cuda`, `VAD_PROVIDER=hybrid`, `STT_WARMUP_ON_STARTUP=true`, `RETRIEVAL_QUERY_STRATEGY=referential_previous`, and the local BGE relevance gate (`RELEVANCE_ENABLED=true`, `BAAI/bge-reranker-v2-m3`, provisional threshold `-1.8`, candidate Top-5, max 3 context chunks). In hybrid mode, WebRTC owns streaming boundaries and Silero validates completed candidates. The measured M14A CORE terminology glossary is a **local-HQ live pilot default** for `cuda` and `cuda_ru` launches when `STT_HOTWORDS` is unset. These are launcher-only defaults; the backend's portable/test defaults remain the fake suggestion provider, CPU STT without hotwords, WebRTC VAD, and relevance disabled. See [terminology live pilot](docs/stt_terminology_live_pilot.md).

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

After the Windows desktop dependencies have been installed, you can instead double-click or run `C:\dev\meeting-copilot\scripts\run-desktop.cmd`. The helper only changes to `desktop` and runs `npm.cmd run dev`; it never starts the WSL backend, Docker Desktop, or LM Studio.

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

### Destructive database-test safety

Database integration tests that truncate or otherwise reset Knowledge Base state must use an explicit isolated PostgreSQL database. The shared test guard requires `KB_TEST_DATABASE_URL` to use the `postgresql+asyncpg` driver and a database name ending in `_test`; there is no fallback to the normal development `DATABASE_URL`. Missing configuration skips destructive fixtures, while an unsafe URL fails before a test engine or session is created.

The normal development database is therefore never an acceptable target for destructive fixtures. Keep migration/destructive validation on an explicitly named test database such as `meeting_copilot_test`.

## Local embedding model setup

The high-quality local launcher also enables a CPU-only, local-cache BGE relevance gate
for live Relevant Context with a provisional `-1.8` raw-logit threshold. Portable
backend defaults leave it disabled. See the [configuration and flag rollback](docs/relevance_gate.md)
and [manual EN/RU validation checklist](docs/bge_live_validation.md).
Raw standalone KB search is unchanged.

Knowledge Base embeddings now use `intfloat/multilingual-e5-small` (384 dimensions,
normalized, `query: ` / `passage: ` prefixes). **Existing BGE chunks must be
explicitly re-embedded before searching or ingesting with E5.** Follow the
[migration and rollback guide](docs/embedding_migration.md). Startup never rewrites
vectors. Local-only loading is the default. If a complete local copy is needed,
download it once from WSL2:

```bash
cd backend
uv run meeting-copilot-models download \
  --model-id intfloat/multilingual-e5-small \
  --destination ~/.meeting-copilot/models/multilingual-e5-small
```

For local desktop development, start the backend with the local model only and optional background warmup enabled:

```bash
export EMBEDDING_MODEL_ID=intfloat/multilingual-e5-small
export EMBEDDING_MODEL_PATH=~/.meeting-copilot/models/multilingual-e5-small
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
  --model-path ~/.meeting-copilot/models/multilingual-e5-small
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


### Milestone 12 — Multilingual STT and retrieval

Milestone 12 extended the English-only speech/retrieval path into a measured EN/RU pipeline instead of enabling multilingual behavior by configuration alone.

Russian STT was benchmarked with `large-v3-turbo` on CUDA using `int8_float16`. A broad English-heavy hotword list improved some technical terms but degraded Russian quality and even caused an unwanted full-sentence translation into English. A narrow project-specific list (`Alembic pgvector FastAPI`) improved Russian technical-term recall without that regression. M12 therefore kept `STT_HOTWORDS` empty. The later M14A measured CORE glossary is now a narrow local-HQ live pilot; broad or generated lists remain prohibited.

The opt-in Russian profile is:

```bash
STT_PROFILE=cuda_ru ./scripts/run-local.sh
```

It uses `large-v3-turbo` on CUDA. The English high-quality profile remains `distil-large-v3.5` on CUDA. Suggestion language now follows the resolved STT language (`en` / `ru`) through the meeting session and provider request instead of assuming English.

The same milestone also exposed a retrieval-language problem. Controlled EN/RU evaluation showed that the original `BAAI/bge-small-en-v1.5` embedding space worked well for English but poorly for Russian-to-English retrieval. A model-specific A/B benchmark selected `intfloat/multilingual-e5-small` (384 dimensions, normalized embeddings, `query: ` / `passage: ` prefixes).

Changing the embedding model was treated as a vector-space migration, not a configuration-only swap:

- stored chunk metadata records the vector-space identity;
- incompatible or untagged vectors fail clearly;
- search returns an actionable mismatch instead of silently mixing spaces;
- re-embedding is explicit and atomic;
- rollback to BGE embeddings requires a matching re-embed;
- document IDs, hashes, source text, and original files are preserved.

The production E5 migration passed live Russian retrieval, including a grounded migrations query. It also confirmed that raw cosine similarity is not a reliable global relevance threshold: no-answer queries could still have high nearest-neighbor scores.

### Milestone 13 — Retrieval relevance and abstention

Milestone 13 separated two questions that vector search alone cannot answer:

```text
retrieval: which KB chunks are nearest?
relevance: does any retrieved chunk actually help answer this utterance?
```

An initial multilingual cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) looked excellent on a clean synthetic benchmark, but live-style calibration exposed a strong distribution shift in Russian. Several valid conversational RU positives scored below zero while a difficult no-answer candidate scored higher than some true positives. Production wiring was reproduced in isolation, ruling out a query-construction mismatch and showing that the model itself was not robust enough for the live RU operating point.

The production relevance architecture introduced in 13B was retained:

```text
E5 retrieve Top-5
→ relevance model scores all candidates once in a batch
→ filter by model-specific threshold
→ preserve original E5 order
→ return at most 3 context chunks
```

Relevance failures are fail-closed: when the gate is enabled, an inference failure yields empty Relevant Context rather than leaking unfiltered E5 candidates. Raw standalone KB Search remains unchanged.

A frozen-candidate multilingual bake-off then compared several rerankers. `BAAI/bge-reranker-v2-m3` was selected for quality: it passed the EN and RU relevance-model policy on all retrievable positives in the controlled set, while the lighter alternatives either failed Russian quality or could not be validated in the current offline runtime. CPU latency is higher, but quality is intentionally the primary criterion for the current local profile.

The local high-quality configuration is:

```bash
RELEVANCE_ENABLED=true
RELEVANCE_MODEL_ID=BAAI/bge-reranker-v2-m3
RELEVANCE_MODEL_PATH=$HOME/.meeting-copilot/models/bge-reranker-v2-m3
RELEVANCE_MODEL_LOCAL_ONLY=true
RELEVANCE_DEVICE=cpu
RELEVANCE_THRESHOLD=-1.8
RELEVANCE_CANDIDATE_K=5
RELEVANCE_MAX_CONTEXT=3
```

`-1.8` is a provisional live-validation threshold, not a universally calibrated probability boundary. BGE exposes raw model-specific logits; E5 cosine `similarity` and BGE `relevance_score` remain separate fields.

Live validation confirmed grounded EN/RU paths for migrations, file storage, access-token lifetime, and background jobs, while no-answer queries correctly produced empty Relevant Context. Candidate-level structured logs now record the original E5 rank, stable document ID, E5 similarity, raw BGE score, threshold, and accept/reject decision without logging document bodies.

One controlled RU background-jobs query remained outside E5 Top-5 in the frozen benchmark, so candidate-retrieval recall and relevance-model recall are reported separately. A live run later retrieved the correct background-jobs document, but the controlled benchmark history is intentionally preserved.

Milestones 13B–13E were finalized in commit:

```text
b853be9d6e8100f40d76de6a93fa74efc3ea70c9
feat: add BGE relevance gate with multilingual validation
```

### Milestone 14 — terminology and guarded semantic recovery

Live runs showed that downstream retrieval can fail when STT destroys a technical entity, for example `access token → Axis Token` or `backend →` a phonetically unrelated phrase. **14A — Domain Terminology STT Benchmark** therefore compared baseline STT against a deliberately narrow project glossary. The measured CORE glossary produced a strong terminology-recall gain and is used as a local-HQ live-pilot default rather than being generated dynamically from KB content.

**14B — TranscriptRepairProvider** added a separate provider-neutral semantic-repair layer. Provider output is never trusted directly: a deterministic policy accepts only minimal changes that restore known CORE terminology and rejects unrelated lexical edits. The GPT-OSS development evaluation produced 4/6 effective required repairs, preserved all 11 controls, introduced no accepted wrong semantic changes or unsupported additions, and blocked one unsafe proposal. Provider self-reported confidence is telemetry only, not a safety signal.

**14C — conditional semantic re-retrieval** runs repair only after the normal E5 + BGE path returns zero accepted context. An accepted changed repair can trigger one second retrieval pass; rejected, unchanged, or failed repairs preserve the original no-context behavior. Raw transcript/history is never rewritten.

**14D — repair provenance** exposes an accepted retrieval-only repair in Relevant Context as a compact `Adjusted for retrieval` indicator such as `pecan → backend`. The Live Transcript remains the immutable STT record. See [transcript repair](docs/transcript_repair.md).

The guiding rule is that raw STT output is evidence, while downstream retrieval may use a separately guarded semantic interpretation with explicit provenance.

### Milestone 15 — retrieval query isolation

The original live retrieval query joined up to three recent quality-accepted utterances. Evaluation showed that this preserved some follow-up recall but also caused stale-topic contamination: a previous topic could continue influencing a new self-contained question.

M15 evaluated `current_only`, `current_plus_previous`, the production `current_rolling` baseline, and a conservative `referential_previous` policy. On the frozen held-out set, `referential_previous` substantially outperformed rolling history while preserving zero false-positive context on the no-context cases. A more permissive v2 heuristic improved one follow-up but violated a topic-switch query-policy guardrail and was rejected.

Production therefore defaults to:

```text
current quality-accepted utterance
+ immediately previous accepted utterance only when v1 detects a reference
→ E5
→ BGE
```

Older history is never included in the retrieval query. `RETRIEVAL_QUERY_STRATEGY=current_rolling` remains an explicit rollback/debug option; `referential_previous_v2` is not a production strategy. M14C repaired-second-pass retrieval uses the same query-context policy. See [retrieval query evaluation](docs/retrieval_query_evaluation.md).

### Milestone 16 — suggestion lifecycle reliability

Live Suggestions use the existing backend `suggestion-N` generation ID as stable lifecycle identity. The desktop keeps one session-scoped lifecycle state and accepts only monotonic transitions:

```text
pending → completed
pending → failed
```

Duplicate/replayed events, older generations, and old-session messages are idempotently ignored instead of creating duplicate cards or archived history. Completed suggestions remain visible while a newer request is pending or fails, with the existing bounded history of 10 completed sets. Starting a fresh meeting or ending the final source clears transient suggestion state. See [suggestion lifecycle](docs/suggestion_lifecycle.md).

### Milestone 17 — authoritative multi-source evidence

Suggestion providers already return context-local evidence references (`K1`, `K2`, ...). M17 kept that protocol and strengthened the backend boundary: references are deduplicated in provider order, invalid refs are dropped, and every emitted chunk ID is revalidated against the exact captured context for that generation.

One suggestion can therefore cite several authoritative KB chunks, including chunks from different documents or multiple passages from the same document. The desktop renders those passages individually rather than collapsing multi-source evidence into a count. Evidence is provenance, not model confidence, and Skills remain behavioral guidance rather than evidence sources. See [evidence attribution](docs/evidence_attribution.md).

### Milestone 18 — post-meeting artifacts and persistent history

When the final audio source is explicitly stopped, the backend waits for pending accepted transcription and can generate one structured post-meeting artifact from the **quality-accepted raw transcript only**:

- concise summary;
- decisions;
- action items with nullable owner/due fields;
- unresolved questions.

The artifact provider does not receive KB context or retrieval-only repair text. Short sessions are skipped, transcript preparation is bounded, and validation removes empty/duplicate items while refusing to infer unstated owner/due values. See [meeting artifact](docs/meeting_artifact.md).

M18B made completed meetings durable. PostgreSQL stores meeting metadata, ordered accepted utterances, and one artifact/status per meeting. Provider failure leaves the meeting and transcript persisted with a failed artifact status. `GET /api/meetings` lists recent meetings and `GET /api/meetings/{id}` returns the ordered transcript and artifact. The desktop Meeting History view reopens persisted meetings after backend restart. See [meeting history](docs/meeting_history.md).

### Milestone 19 — meeting search baseline and semantic-search research

Production Meeting History search is PostgreSQL full-text search, not vector search. An additive search index builds a GIN-backed `tsvector` with language-neutral `simple` tokenization for EN/RU. Decisions, action items, owner/due values, and unresolved questions receive weight A; summary receives B; accepted raw transcript receives C. `GET /api/meetings/search` returns bounded meeting-level results, and the desktop History view switches cleanly between recent meetings and search results.

The M19A synthetic development baseline reached Hit@1/MRR `0.824` with `1.000` no-result precision and about `23 ms` mean local query latency. Subsequent semantic experiments deliberately remained evaluation-only:

- **M19B:** multilingual E5 greatly improved answerable ranking (`0.833` Hit@1 on the frozen set) but returned a meeting for every no-answer query. Simple RRF added no Top-3 benefit and increased latency.
- **M19B.1:** a development-calibrated cosine gate reached `0.900` blind no-answer abstention but falsely abstained on `55.9%` of answerable queries, demonstrating that nearest-neighbor similarity is not an answerability score.
- **M19B.2:** the existing `BAAI/bge-reranker-v2-m3` cross-encoder improved abstention on observed development queries but still rejected about `27%` of valid searches; Top-3 reranking corrected no E5 Top-1 mistakes and introduced regressions. No production policy or threshold was frozen.

The resulting production decision is intentionally conservative: keep PostgreSQL lexical search. E5 remains strong evidence for semantic candidate retrieval, but neither cosine thresholds nor the tested cross-encoder produced an acceptable relevance/abstention trade-off for Meeting History. See [meeting search](docs/meeting_search.md).

### Milestone 20 — cross-meeting Action Items

M20 turns the structured action items already extracted by M18 into persistent user-managed workflow state without adding another AI call. A dedicated `meeting_action_items` table materializes validated artifact actions with stable `(meeting_id, source_index)` identity, preserves the extracted text/owner/due values exactly, and tracks only user workflow state (`open` or `completed`). Artifact persistence and action-item materialization share a transaction, duplicate persistence is idempotent, and meeting deletion cascades to its tasks. Existing ready artifacts can be materialized with the explicit idempotent backfill command documented in [action items](docs/action_items.md).

The HTTP surface provides `GET /api/action-items` with `open`, `completed`, or `all` filtering and `PATCH /api/action-items/{id}` to complete or reopen an item. Because `due` remains free-form meeting language rather than a parsed date, lists use deterministic source-meeting recency/source-index ordering instead of pretending those values are sortable timestamps.

The desktop has a separate Action Items view with Open/Completed states, optional owner/due display, and source-meeting navigation through the existing Meeting History detail view. Task completion is durable across backend restarts. M20 does not rerun extraction, infer new owner/due values, modify meeting search, or introduce task embeddings, notifications, calendar sync, or external task integrations.

### Live transcription profiles

The portable default is `STT_PROFILE=cpu` with `VAD_PROVIDER=webrtc`: `base.en` on CPU with INT8 and the existing mode-3 WebRTC segmentation. The benchmark-selected high-quality local profile is enabled only with `STT_PROFILE=cuda` and `VAD_PROVIDER=hybrid`, selecting `distil-large-v3.5` on CUDA with `int8_float16`. Hybrid keeps WebRTC's proven low-latency boundaries and passes each completed candidate unchanged to the explicitly configured CPU-only Silero validator. No hardware or provider fallback is automatic. Both retain English, beam size one, `condition_on_previous_text=false`, and faster-whisper `vad_filter=false`.

Run backend commands in WSL2 with the virtual environment on the native Linux filesystem:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
```

For portable development:

```bash
cd backend
STT_PROFILE=cpu VAD_PROVIDER=webrtc uv run uvicorn meeting_copilot_backend.main:app --app-dir src --reload --host 0.0.0.0 --port 8765
```

For the CUDA profile, first inspect CTranslate2 with `uv run meeting-copilot-stt-benchmark gpu-check`. Install the optional project GPU dependencies in the local environment when needed (`uv sync --extra gpu`), then use the launcher, which discovers the installed NVIDIA package library directories before Python starts:

```bash
cd backend
STT_PROFILE=cuda VAD_PROVIDER=hybrid STT_WARMUP_ON_STARTUP=true ./scripts/run-backend-gpu.sh
```

The first use of `distil-large-v3.5` may download the model through normal faster-whisper caching; do that deliberately and restart once cached before evaluating startup timing. The warmup task loads the same locked backend as real transcription without delaying FastAPI readiness. It logs configuration and readiness timing, and an invalid CUDA runtime fails clearly rather than silently switching to CPU.

The benchmark decision favors `distil-large-v3.5` for this engineering workload: technical-term recall improved from 56.2% to 81.2%, WER from 26% to 14%, and median RTF remained about 0.03. `large-v3-turbo` had slightly lower WER but lower technical-term recall. This is a workload-specific choice, not a universal model ranking. `no_speech_prob` remains diagnostic-only and TranscriptQualityGate remains the reasoning boundary.

The initial 29-clip VAD benchmark did not justify a detector change because WebRTC and Silero both achieved full recall and noise rejection. Later live E2E captured five genuine WebRTC-positive noise segments transcribed as “you.” The evaluated Silero configuration rejected all five while accepting the three paired real-speech captures. A pure streaming Silero boundary path then reintroduced false transcripts after its timing was reduced. The high-quality local profile therefore uses `VAD_PROVIDER=hybrid`: WebRTC keeps the established boundary behavior and Silero validates each completed candidate. WebRTC remains the portable default and pure `silero` remains an explicit experimental option.

Hybrid mode retains WebRTC's bounded streaming segmentation per source: 200 ms pre-roll, 160 ms confirmation, and 300 ms hangover. Once WebRTC completes a candidate, the CPU-only Silero validator runs over the full original PCM segment with threshold 0.5, minimum speech 160 ms, minimum silence 300 ms, and 100 ms padding. It returns only a yes/no result: accepted candidates are passed byte-for-byte to STT and rejected candidates never invoke Whisper. Validation adds only its wall-clock compute time after the established WebRTC boundary; it never trims or reconstructs phrase boundaries.

`STT_HOTWORDS` is an optional explicit faster-whisper argument. For `scripts/run-local.sh`, an exported value takes precedence over `.env.local`; either overrides the measured CORE glossary default on `cuda` and `cuda_ru`. An explicit `STT_HOTWORDS=""` disables hotwords. The portable CPU profile remains without default hotwords. No hotwords are derived from Knowledge Base documents, Skills, transcripts, or repository content. Do not use broad or generated lists. For a controlled override:

```bash
export STT_HOTWORDS="Alembic pgvector FastAPI"
```

The setting changes neither beam size, temperature, VAD provider, nor an `initial_prompt`.

### Live STT diagnostic capture

For the opt-in `cuda_ru` profile and controlled no-hotwords/narrow-hotwords
manual runs, see [Russian live experiment](docs/russian_live_experiment.md).
English remains the default high-quality local profile, while `cuda_ru` is the
explicit Russian profile. Knowledge Base retrieval is multilingual through
`intfloat/multilingual-e5-small`, followed by the BGE relevance gate.

When investigating a live-transcription discrepancy, opt in to saving the exact finalized VAD segment passed to faster-whisper. This diagnostic mode is disabled unless `STT_DEBUG_CAPTURE_DIR` is non-empty. Captured WAV files can contain private meeting speech: inspect only what is needed and delete the directory after debugging. The default local directory is ignored by Git.

```bash
cd /mnt/c/dev/meeting-copilot
export STT_DEBUG_CAPTURE_DIR="$PWD/backend/data/stt_debug"
./scripts/run-local.sh
```

Start Electron separately on Windows with `C:\dev\meeting-copilot\scripts\run-desktop.cmd`. Speak these controlled phrases, then leave 10–20 seconds of ordinary background noise:

```text
PostgreSQL.
Use PostgreSQL.
The FastAPI backend owns transaction orchestration.
Alembic migrations must target an explicitly configured database.
Use PostgreSQL, not SQLite.
We should keep database migrations separate from application startup.
```

After stopping the meeting and backend, list artifacts without exposing their audio contents:

```bash
find backend/data/stt_debug -maxdepth 1 -type f -printf '%f\n'
```

Replay one captured WAV with the active production STT configuration (model, device, compute type, decoding options) but without VAD, retrieval, database, Electron, or LM Studio:

```bash
cd backend
uv run meeting-copilot-stt-debug replay data/stt_debug/<captured-file>.wav
```

Each artifact is mono, 16 kHz, signed 16-bit little-endian PCM in a WAV container. The capture occurs before transcription and writes the original concatenated PCM bytes without resampling, normalization, filtering, gain changes, or further trimming. If the saved WAV sounds clipped or incomplete, investigate capture/resampling/VAD segmentation. If it sounds good but replay produces the same bad transcript, investigate STT/model vocabulary behavior. If replay is materially better, compare the live and replay STT configuration or state. A capture-write failure only logs a warning and never stops transcription.

### Hard-negative VAD and terminology experiments

The following commands are offline diagnostics only. They do not change live WebRTC VAD, the production STT configuration, the Transcript Quality Gate, or apply a `no_speech_prob` threshold.

Run the configured CPU-only Silero detector against the three known speech captures and five WebRTC-positive noise captures. Each result reports the known WebRTC history plus Silero `detected_speech`, segment count, total speech duration, and speech ratio:

```bash
cd backend
DEBUG_DIR=data/stt_debug
uv run meeting-copilot-stt-benchmark vad-hard-negative \
  --speech \
    "$DEBUG_DIR"/*_microphone_000001.wav \
    "$DEBUG_DIR"/*_microphone_000002.wav \
    "$DEBUG_DIR"/*_microphone_000003.wav \
  --noise \
    "$DEBUG_DIR"/*_microphone_000004.wav \
    "$DEBUG_DIR"/*_microphone_000005.wav \
    "$DEBUG_DIR"/*_microphone_000006.wav \
    "$DEBUG_DIR"/*_microphone_000007.wav \
    "$DEBUG_DIR"/*_microphone_000008.wav
```

Compare one captured terminology clip with and without explicit experimental hotwords. CUDA replay uses the existing runtime wrapper so the same NVIDIA-library discovery is used as normal GPU startup:

```bash
cd backend
DEBUG_DIR=data/stt_debug
STT_PROFILE=cuda ./scripts/run-backend-gpu.sh -- \
  meeting-copilot-stt-debug replay "$DEBUG_DIR"/*_microphone_000003.wav

STT_PROFILE=cuda ./scripts/run-backend-gpu.sh -- \
  meeting-copilot-stt-debug replay "$DEBUG_DIR"/*_microphone_000003.wav \
  --hotwords "Alembic pgvector FastAPI"
```

Optionally repeat the second command for captures `000001` and `000002`. The replay prints the resolved STT configuration, hotwords, hypothesis, diagnostics, and latency. Its `--hotwords` option is explicit and separate from the local-HQ live pilot; neither uses an `initial_prompt`. Retain the terminal output for the baseline and hotword replay, the Silero per-file report, and the captured-file names. Share WAV files only through an appropriate private channel and with participant consent.
