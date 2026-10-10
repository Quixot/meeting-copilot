# Experimental Russian live end-to-end test

`STT_PROFILE=cuda_ru` explicitly selects `large-v3-turbo`, CUDA,
`int8_float16`, Russian (`ru`), beam size 1, no previous-text conditioning,
and no faster-whisper VAD filter. No hardware/language detection or fallback
is added. Existing explicit STT overrides still apply; remove conflicting
overrides from the shell and `.env.local` before comparing runs.

English remains the local launcher's default: `cuda` / `distil-large-v3.5` /
`en`. The portable backend default remains `cpu` / `base.en`. Hybrid VAD,
TranscriptQualityGate rules, and Suggestions are unchanged. Retrieval still
uses the English-oriented `BAAI/bge-small-en-v1.5`: this experiment intentionally
tests that boundary rather than masking it with multilingual embeddings.

## Two manual runs

Start Docker Desktop and LM Studio as usual. Run from WSL2, restarting the
backend between runs. Model initialization may need cached weights or a
manual first download; no real inference is run by deterministic tests.

```bash
cd /mnt/c/dev/meeting-copilot
# A: explicitly empty so a previous environment/.env.local hint cannot leak in
STT_PROFILE=cuda_ru STT_HOTWORDS="" ./scripts/run-local.sh
```

```bash
cd /mnt/c/dev/meeting-copilot
# B: the narrow vocabulary only
STT_PROFILE=cuda_ru STT_HOTWORDS="Alembic pgvector FastAPI" ./scripts/run-local.sh
```

Check the startup summary for `hybrid`, `cuda_ru`, `large-v3-turbo`, `ru`,
and the expected hotwords. Launch the same native Windows desktop in both
runs using `C:\dev\meeting-copilot\scripts\run-desktop.cmd`.

Speak the same phrases with short pauses in each run:

```text
Сегодня мы обсудим архитектуру нового сервиса.
Нужно проверить соединение с базой данных.
Бэкенд написан на FastAPI и использует PostgreSQL.
Миграции Alembic должны запускаться отдельно от приложения.
Для поиска мы используем pgvector.
Для этой задачи лучше использовать PostgreSQL, а не SQLite.
Нужно обновить Docker Compose и перезапустить backend.
Хорошо.
Спасибо.
Понятно.
Нам нужно решить, как запускать миграции базы данных отдельно от приложения.
```

Then leave 20–30 seconds of ordinary room noise. Keep Knowledge Base documents,
meeting instructions, Skills, and provider settings identical across both runs.

## Observation checklist

For each phrase record raw transcript, perceived speech-to-transcript latency,
the INFO `Transcript quality ... accepted_for_reasoning=True|False reasons=...`
decision, whether Relevant Context appeared and was relevant, whether Suggestions
appeared, their usefulness and language. Record whether each short filler reaches
reasoning; do not assume the English gate handles them correctly. For room noise,
record false transcript count. No full transcript is added to quality-gate logs.

Classify findings separately: A — VAD/STT accuracy and noise suppression;
B — meaningful/filler gate behavior; C — Russian retrieval against English
embeddings; D — Suggestions usefulness/language. Good STT with poor retrieval
suggests a multilingual embedding experiment; poor filler filtering suggests
a multilingual gate experiment; wrong-language Suggestions suggest a language
policy experiment. Do not change any of those layers until results are reviewed.

Do not commit before Alex's live experiment. Possible eventual commit:
`feat: add experimental Russian live STT profile`.

## Suggestion language and term fidelity (Milestone 12E)

The resolved STT language is passed through the session coordinator into
`SuggestionRequest.language` (`en` or `ru`). Provider prompts explicitly request
English or Russian human-readable text; kind enums and evidence references stay
unchanged. Technical names from conversation/knowledge must be preserved rather
than translated or rewritten. Unsupported/unspecified STT languages fail explicitly
at suggestion-session configuration; no language detector or fallback is added.
This is a prompt policy, not an output-language classifier or a guarantee of model
compliance. Real verification remains manual.

Run the Russian no-hotword command above and speak:

```text
Для этой задачи лучше использовать PostgreSQL, а не SQLite.
Нужно обновить Docker Compose и перезапустить backend.
Миграции Alembic должны запускаться отдельно от приложения.
```

Check that the generation-start log shows `language=ru`, every emitted suggestion
uses Russian natural-language text, and PostgreSQL, SQLite, Docker Compose,
backend, and Alembic are not distorted (in particular, no “Backer Compose”).
Silence is still a valid suggestion result.

Stop the backend, then run the English regression from the repository root:

```bash
STT_PROFILE=cuda STT_HOTWORDS="" ./scripts/run-local.sh
```

Say the same ideas in English. Verify `language=en` in generation logs, English
suggestions, and unchanged technical names. Use the same native Windows desktop
launcher. No STT/VAD/gate/retrieval/model/decoding/deduplication settings are changed
by this language policy. Suggested commit after verification:
`feat: add explicit suggestion language policy`.
