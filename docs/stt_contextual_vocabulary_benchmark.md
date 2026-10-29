# M21A contextual STT vocabulary benchmark

M21A is an evaluation of a small, manually curated Python glossary. It does not change the local launcher, `STT_PROFILE`, `STT_HOTWORDS` precedence, faster-whisper settings, VAD, transcript handling, or retrieval. It never reads Knowledge Base chunks to build hotwords.

## Current evidence and decision

**NOT EVALUATED.** The tracked [48-clip manifest](../backend/data/stt_contextual_benchmark/manifest.jsonl) is ready, but its microphone WAVs are not present. The dry run reports all 48 as missing. No real CUDA inference or same-WAV replay has been performed for M21A. Baseline, CORE, CORE + Python, per-term, control, Russian, hallucination, and latency metrics are therefore unavailable. The apparent improvement after a term was previously recognized has **not** been shown to be persistent adaptation. The current inference configuration has `condition_on_previous_text=false`, no transcript-history prompt, and no weight update; the replay experiment below is still needed to rule out hidden state or configuration effects. Pronunciation, surrounding context, and segmentation are plausible explanations, not measured conclusions. Do not promote a Python glossary or start M21B runtime topic composition from this unmeasured corpus.

## Corpus and exact configurations

The manifest has 36 English clips (6 isolated terms, 12 natural Python sentences, 6 acoustic hard negatives, 6 ordinary controls, 6 unrelated technical controls) and 12 Russian clips (6 Python-term sentences, 6 ordinary controls). It includes short and longer speech, repeats `AsyncIO`, `GIL`, `CPython`, and `TaskGroup`, and tests ordinary words that could be biased toward `GIL`, `Python`, `async`, or `task`. Record each reference exactly as written in mono 16 kHz, 16-bit PCM WAV under `backend/data/stt_contextual_benchmark/wav/`. The WAVs and generated reports are ignored by Git. Use the same WAV bytes for every comparison; do not revise references after hearing outputs.

The deliberately small Python glossary has **12 terms**, in this exact order:

```text
Python CPython AsyncIO GIL coroutine awaitable TaskGroup ExceptionGroup contextvars subinterpreter free-threaded PyPy
```

`asyncio` case variants are deduplicated to `AsyncIO`. The terms were selected from the [Python asyncio task documentation](https://docs.python.org/3.15/library/asyncio-task.html), [Python glossary](https://docs.python.org/3/glossary.html), [thread state/GIL documentation](https://docs.python.org/3.15/c-api/threads.html), and [subinterpreter documentation](https://docs.python.org/3.15/c-api/subinterpreters.html). `PyPy` is a manually selected comparison term, not extracted from the imported archive. This is not a broad/generated vocabulary.

The three named configurations are `baseline` (no hotwords), `core` (the unchanged measured M14A CORE string), and `core_python` (CORE followed by the 12 terms above). The runner uses the existing `cuda` English and `cuda_ru` Russian profiles; only `hotwords` differs within each language. The evaluation helper treats an explicitly supplied empty hotword string as no hotwords, while production precedence remains unchanged.

## Manual recording and CUDA runs

From WSL Ubuntu, first inspect the missing files without loading a model:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
uv run python -m meeting_copilot_backend.stt_contextual_benchmark benchmark \
  --manifest data/stt_contextual_benchmark/manifest.jsonl \
  --output data/stt_contextual_benchmark/results/m21a.json --dry-run
```

After recording and checking all 48 WAVs, run the three-way comparison. The output path is protected from accidental overwrite. This is a manual real-model run, separate from unit tests:

```bash
HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- python -m meeting_copilot_backend.stt_contextual_benchmark benchmark \
  --manifest data/stt_contextual_benchmark/manifest.jsonl \
  --output data/stt_contextual_benchmark/results/m21a.json \
  --language all --mode all
```

For same-WAV replay, run this as a fresh process, then repeat it from another fresh process into a different output file. The first pass of each target is the fresh-model observation; repeated passes, three unrelated/related context clips, and repeated passes afterward use the same loaded model instance. The report records the process ID, resolved configuration and hotwords, WAV SHA-256, raw and normalized hypotheses, diagnostics, latency, and RTF. It rejects a WAV changed during the run. Repeat for `core` and `core_python`, and for Russian target clips if those terms are under investigation.

```bash
HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- python -m meeting_copilot_backend.stt_contextual_benchmark repeatability \
  --manifest data/stt_contextual_benchmark/manifest.jsonl \
  --output data/stt_contextual_benchmark/results/replay-en-core-1.json \
  --mode core \
  --target-id en_iso_01 --target-id en_iso_02 --target-id en_iso_03 --target-id en_iso_04 \
  --context-id en_ordinary_01 --context-id en_technical_01 --context-id en_python_01
```

The replay report separately flags variation before context, variation after context, and a change in the set of hypotheses across context. A changed hypothesis alone is not proof of learning: compare the stages and repeat the fresh-process run to separate state effects from ordinary decode variation. If byte-identical input changes consistently only after context, investigate runtime state and configuration before using any adaptive logic. If it stays stable across fresh and repeated processes, the observation does not support persistent adaptation; context, pronunciation, or segmentation still need separate study.

## Scoring and promotion boundary

The JSON report preserves per-utterance raw outputs, diagnostics, configuration, WER/CER, term matches, unexpected glossary terms, and possible Russian-to-English translation flags. It aggregates exact and normalized target recall, per-term counts and rates, WER/CER by language and category, control hallucinations, likely normal-word substitutions, median/p95 latency, and median/p95 RTF. Term matching uses whole normalized tokens, not substring or fuzzy semantic matches. Unexpected terms are counted against the same CORE + Python universe in all three modes.

The decision compares CORE + Python against CORE, while retaining baseline separately. `STRONG_WIN` requires at least 0.10 overall normalized-recall gain, no language-level target loss, no new glossary hallucinations, no control WER increase, and no new Russian translation flag. `MIXED` allows a smaller gain or minor control change. `NO_GO` covers less than 0.05 gain, new glossary bias, substantial control regression, language-level target loss, or new Russian translation flags. Review individual substitutions and naturalness manually before any future promotion; this score is not permission to change production defaults.
