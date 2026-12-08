# S1 speech benchmark trace

S1 records measurements from the existing live audio, VAD, Whisper, retrieval,
and suggestion paths. It does not change VAD thresholds, STT settings,
transcript rendering, retrieval, or suggestion behavior. No audio is saved by
this recorder. `STT_DEBUG_CAPTURE_DIR` is a separate, optional WAV feature;
leave it unset for text-only benchmark runs.

## Five-minute YouTube playback run

1. Choose a normal English-language YouTube playback interval. Use the desktop
   application's existing **Start System Audio** control, not a new integration.
   Keep the microphone capture off for this simple single-channel run. The
   `system` channel is not a speaker identity.
2. In WSL2, copy
   `docs/examples/speech_benchmark_metadata.json` to
   `backend/data/speech_benchmark/metadata.json`. Edit the canonical video URL,
   start/end offsets in seconds, and playback speed. The metadata file is local
   and Git-ignored. Record pauses, seeks, advertisements, other audio, or capture
   problems as enumerated `interruptions` with a relative playback second. A
   URL's extra query parameters are discarded; only the video ID is retained.
3. From the repository root in WSL2, start the usual backend with the opt-in:

   ```bash
   export SPEECH_BENCHMARK_TRACE=true
   export SPEECH_BENCHMARK_METADATA_FILE=/mnt/c/dev/meeting-copilot/backend/data/speech_benchmark/metadata.json
   ./scripts/run-local.sh
   ```

   Launch the desktop app normally on Windows with `scripts\run-desktop.cmd`.
   The launcher preserves exported benchmark settings over `.env.local`. Without
   `SPEECH_BENCHMARK_TRACE=true`, recording is disabled. If metadata is absent,
   the manifest explicitly contains null video fields; invalid metadata
   disables recording with a backend warning.
4. Start **System Audio** capture, start browser playback at the recorded video
   offset and at normal speed or the declared speed, run for about five minutes,
   then stop **System Audio** capture. The first successful `audio.start` creates
   one run for that meeting session; the last `audio.stop` closes it. If a
   connection drops, the run closes and records `stream.disconnected` instead.
5. Find the run ID in the backend log. Wait for its
   `backend/data/speech_benchmark/runs/<run-id>/manifest.json` status to become
   `complete`. Validate in WSL2:

   ```bash
   cd backend
   UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend" \
     uv run --no-sync python -m meeting_copilot_backend.speech_benchmark_trace \
     validate data/speech_benchmark/runs/<run-id>
   ```

   A nonzero exit means the trace is incomplete or malformed. The validator
   prints event counts and errors. Review `dropped_events`; any drop makes a
   trace unsuitable for exact offline comparison. The recorder also logs
   overflow and writer failure counts without printing transcript text.

Use normal YouTube playback for live tests. Do not download videos as part of
this workflow. Store audio for replay only when it is appropriately licensed or
authorized. Traces contain spoken text, so keep real-run files local.

## Format version 1

Each run has exactly one `trace.jsonl` and one `manifest.json`. The trace has
one JSON event per line. Required common fields are `version`, `seq`, `t_ms`,
and `type`. `seq` is the recorder enqueue order across channels. `t_ms` is the
backend monotonic elapsed time from run creation; it is **not** a frontend or
YouTube clock. `source` is `system` or `microphone` where applicable.
`chunk_id` is assigned when the backend observes `speech.started`; its numeric
suffix increases across the run. A chunk's events may be separated by events
from the other channel or by asynchronous inference.

| Event | Additional fields | Meaning |
| --- | --- | --- |
| `stream.started`, `stream.stopped`, `stream.disconnected` | `source` | Capture channel lifecycle. |
| `acoustic.started` | `source`, `chunk_id` | VAD speech-start event was observed. |
| `acoustic.ended` | `source`, `chunk_id`, `duration_ms`, `boundary_reason` | VAD completion; reason is `silence`, `silero_end`, or `stop`. |
| `vad.decision` | `source`, `chunk_id`, `accepted` | Hybrid Silero admission, or `true` for other providers. |
| `transcription.result` | `source`, `chunk_id`, `text`, `language`, `diagnostics`, `transcription_ms` | Exact text returned by the current Whisper wrapper, including empty text, before quality filtering. |
| `transcription.error`, `pipeline.error` | `source`, `chunk_id` | Failure before or after a raw result, respectively. |
| `quality.decision` | `source`, `chunk_id`, `accepted`, `reasons` | Existing reason-for-RAG gate; omitted for empty Whisper results. |
| `retrieval.trigger` | `source`, `chunk_id` | Accepted text handed to the existing retriever. |
| `context.updated`, `context.error` | Count only for update | Existing retrieval outcome; no query or document content. |
| `suggestion.trigger`, `suggestion.started`, `suggestion.updated`, `suggestion.error` | Count and generation ID where available | Existing suggestion lifecycle; no prompts or suggestion text. |

The manifest has run and schema version, run/session IDs, UTC wall-clock start
and finish for locating files, the backend monotonic clock label, video
metadata, event counts, dropped count, writer status, and safe STT settings.
`stt.fingerprint_sha256` hashes the complete active `TranscriptionConfig`,
including hotwords; the manifest reports only `hotwords_present` and never
stores the hotword text. It never stores API keys, Knowledge Base text, or LLM
prompts. The event queue holds at most 512 entries; a Whisper result above
32,768 characters is dropped and reported rather than retained unboundedly.
The run directory is Git-ignored. A synthetic example is in
`docs/examples/speech_benchmark_trace/`.
Regenerate that example without audio or a model from `backend/` with
`uv run --no-sync python scripts/generate_speech_benchmark_example.py ../docs/examples/speech_benchmark_trace`.

## Measurement limits

- `acoustic.started` is the **observed VAD start event**, after the existing
  160 ms WebRTC confirmation; `acoustic.ended` is the observed completion after
  the existing silence hangover. They are not sample-accurate word boundaries.
  `duration_ms` is the VAD voiced duration, not necessarily the entire PCM
  payload including pre-roll and trailing silence.
- The Whisper wrapper joins its internal faster-whisper pieces. The trace
  records that exact application-level result, not individual decoder tokens.
- `transcription_ms` retains the service's existing wall-time measure, which
  includes waiting for its model lock and optional STT debug capture.
- Retrieval and suggestion trigger timestamps are enqueue/dispatch observations.
  They do not measure E5, BGE, or LLM internals. No semantic decisions or
  question labels exist in S1.
- Browser playback position is manually recorded in the manifest. No frontend
  and backend monotonic clocks are assumed to share an origin.
