# Architecture

## Current architecture

Meeting Copilot currently has two processes:

- `desktop/` is an Electron application with a React and TypeScript renderer built by Vite.
- `backend/` is a Python 3.13 FastAPI service managed by uv.

The desktop opens a minimal window and React renders the application UI. The renderer connects directly to the backend WebSocket at `ws://127.0.0.1:8765/ws` by default. The backend also provides `GET /health` for a simple HTTP connectivity check.

## Windows and WSL2 boundary

Development uses the same repository from two environments:

- Windows: `C:\dev\meeting-copilot`, where Electron is developed, executed, and verified with Windows Node.js and npm.
- WSL2 Ubuntu: `/mnt/c/dev/meeting-copilot`, where the Python backend is developed and run with Python, uv, pytest, and Ruff.

Windows normally forwards `localhost` traffic to WSL2. With that setting available, Electron on Windows reaches Uvicorn in WSL2 through `127.0.0.1:8765`. If localhost forwarding is disabled or a different host is needed, set `VITE_BACKEND_HTTP_URL` before starting the desktop application.

When a development agent is operating from WSL2, it must launch or test the desktop through `powershell.exe` or `cmd.exe` so Windows Node.js, npm, and Electron are used. WSLg Electron is not a valid desktop verification path. Linux and Windows Electron dependencies must remain separate; platform-specific `node_modules` cannot be shared between the two environments.

## Responsibilities

Live Relevant Context optionally gates E5 Top-5 candidates through a CPU multilingual
cross-encoder, preserves E5 order among raw-logit threshold survivors, and exposes
at most three chunks. It fails closed to empty context on relevance-model failure;
standalone KB search remains raw. See [relevance gate](relevance_gate.md) for configuration,
concurrency/cancellation safety, evidence limitations and manual verification.

M14C adds an opt-in conditional fallback after TranscriptQualityGate acceptance:
raw STT → existing E5 retrieval → BGE relevance → context. Only a successfully
completed first pass with zero BGE-accepted context may call the guarded M14B
repair provider once. An accepted changed repair can form a retrieval-only query
for a second E5 and BGE pass under the same settings. Unchanged/rejected repairs,
provider failures, and second-pass misses preserve the original no-context result.
The same session generation invalidates stale work across both passes. Raw
transcript events and Suggestions history are unchanged. See
[transcript repair](transcript_repair.md); M14D UI/provenance remains future work.

Production Knowledge Base vectors use multilingual E5-small with explicit query
and passage prefixes and a shared typed embedding profile. Each chunk's existing
metadata records its vector-space identity. Legacy/mismatched vectors are rejected;
an operator-only atomic re-embedding CLI migrates stored texts without changing IDs
or chunking. See [migration and rollback](embedding_migration.md).

- Python owns business logic and future AI-related work.
- Electron is the small desktop and operating-system integration shell.
- React owns presentation and backend connection status.

No business logic belongs in Electron for this milestone.

## Realtime speech segmentation

Each source-tagged 20 ms PCM stream has its own backend AudioIngestor, mode 3 WebRTC VAD detector, and segmentation state. System and microphone frames are never mixed.

The segmenter uses 200 ms of in-memory pre-roll, 160 ms of consecutive voiced frames before a speech.started event, and 300 ms of silence before speech.ended. It emits source-tagged events over the existing audio WebSocket and makes a completed in-memory segment available to a future transcription component. It does not persist or transcribe audio.

## Local transcription

Completed in-memory speech segments are passed from the segmentation result to a focused transcription service. The service lazily loads one faster-whisper base.en model in the WSL2 backend, performs CPU INT8 inference outside the asyncio event loop, and emits source-tagged transcript events over the existing audio WebSocket.

Transcripts are displayed only in the current desktop session. The backend does not persist audio or transcript text. WebRTC VAD remains authoritative for segmentation, so faster-whisper VAD filtering is disabled.

Version 1 intentionally uses the English-only base.en model. Multilingual transcription is a planned extension; it can switch the centralized transcription configuration to a multilingual model without changing the transport, segmentation, WebSocket, or UI boundaries.

## Future extension points

Future milestones may add domain services to the Python backend and additional presentation components to React. The current HTTP and WebSocket boundary provides a stable place for those capabilities without prescribing their implementation today.


### Transcript quality gate

The backend separates a raw transcript from a reasoning transcript. Every completed faster-whisper result continues to emit transcript.completed for the current-session Live Transcript UI. Before it enters the shared retrieval or suggestion histories, a deterministic TranscriptQualityGate conservatively excludes clearly empty, filler-only, or pathologically repetitive text.

The gate is local, cheap, and provider-independent: it does not use a database, embeddings, an LLM, or frontend state. Accepted text can still be declined later by the narrower retrieval query-worthiness rules. Rejected text is not retained in either reasoning history, so it cannot trigger retrieval or suggestion generation or contaminate a later meaningful turn.

The backend records faster-whisper segment diagnostics (maximum no_speech_prob and duration-weighted avg_logprob and compression_ratio) for diagnostics only. They are not filtering thresholds in this version. Future work can benchmark Whisper/VAD quality using those observations before changing STT configuration.


## STT benchmark harness

Milestone 11A adds a local, reproducible benchmark harness; it does not select, install, or change an STT model. The harness creates an isolated FasterWhisperBackend using explicit settings that default to the production base.en, CPU, INT8, English, beam-size-one configuration. It reuses the production wrapper's WAV-to-PCM segment inference, transcript parsing, and faster-whisper diagnostic aggregation without touching the live meeting singleton.

A local corpus uses JSONL entries in backend/data/stt_benchmark/manifest.jsonl and mono 16 kHz 16-bit PCM WAV files under audio/. The committed manifest.example.jsonl contains synthetic metadata only. Audio, the real manifest, and generated reports are ignored because recordings and report hypotheses may be sensitive.

The benchmark records WER/CER for expected-speech samples, lightweight normalized technical-term recall, non-trivial silence/noise hallucinations, TranscriptQualityGate confusion metrics, and per-sample plus aggregate real-time factors. Model construction is timed once per benchmark process; first transcription and subsequent samples are warm-process timings, not repeated cold-start measurements.

Milestone 11B keeps that single-run path and adds two report-safe experiment tools. `gpu-check` imports CTranslate2 only to inspect CUDA visibility and supported compute types; it never constructs a Whisper model. New benchmark reports include bounded runtime metadata, while comparison remains backward-compatible with Milestone 11A reports that lack it. `compare` reads saved JSON only, rejects mismatched sample IDs or decoding settings, and reports aggregate deltas, category WER/CER, per-sample exact-match changes, technical-term transitions, and expected-silence hypotheses with independent Quality Gate outcomes. The control is `base.en` CUDA `int8_float16`; larger CUDA models are candidates. Production remains `base.en` CPU INT8 pending a human review of this evidence.

Milestone 11C adds an offline VAD experiment, not a live detector switch. Its WebRTC adapter feeds each local PCM WAV through the existing `WebRtcSpeechDetector` and `SpeechSegmenter`, including the production mode-3 settings, confirmation, pre-roll, hangover, and EOF flush. The comparison candidate is the lazy CPU-only `faster_whisper.vad` Silero implementation (`VadOptions` and `get_speech_timestamps`), configured explicitly with threshold 0.5, 160 ms minimum speech, 300 ms minimum silence, and 100 ms padding. It runs independently of Whisper transcription. Reports provide clip-level speech/noise detection, per-category breakdowns, segments, duration ratios, and VAD timing; the corpus has no frame-level annotations, so it cannot establish boundary accuracy. VAD admission, Whisper `no_speech_prob`, and TranscriptQualityGate are deliberately separate decisions.

Milestone 11 finalizes explicit speech providers from benchmark and live-capture evidence. `STT_PROFILE=cpu` remains the portable default (`base.en`, CPU, INT8) and `VAD_PROVIDER=webrtc` remains the portable VAD default. The local high-quality profile explicitly selects `STT_PROFILE=cuda` (`distil-large-v3.5`, CUDA, `int8_float16`) and `VAD_PROVIDER=hybrid`. No hardware, VAD, or runtime CPU fallback is automatic. The GPU launcher discovers optional `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` package library directories before Python starts. An explicit startup warmup loads the same `TranscriptionService` backend under its existing async lock without blocking FastAPI readiness; it is cancelled cleanly on shutdown. Hybrid uses the existing WebRTC `SpeechSegmenter` unchanged for independent 20 ms streaming boundaries, then runs CPU-only Silero validation over the full completed candidate. The validator uses threshold 0.5, minimum speech 160 ms, minimum silence 300 ms, and padding 100 ms, but returns only a yes/no decision and never trims or reconstructs the original PCM. This preserves WebRTC's established phrase boundaries while rejecting the observed WebRTC-positive hard negatives before Whisper. The rolling pure-Silero adapter remains an explicit experimental provider, not the local default. Faster-whisper `vad_filter` remains disabled; diagnostic-only `no_speech_prob`, `asyncio.to_thread` inference, and TranscriptQualityGate remain unchanged. M14A.2 adds only the measured CORE hotword default to local `cuda` and `cuda_ru` launcher runs; explicit `STT_HOTWORDS`, including empty, takes precedence, and portable CPU STT remains without default hotwords. The choice favors the engineering corpus's 81.2% technical-term recall for distil-large-v3.5 over large-v3-turbo's 75.0%, despite the latter's slightly lower WER.
