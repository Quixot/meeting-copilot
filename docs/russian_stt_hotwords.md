# Milestone 12B: Russian terminology hotword A/B

Reuse the exact Milestone 12A normalized WAVs and active manifest. Keep the baseline JSON unchanged. This experiment adds only the explicit faster-whisper `hotwords` decoding argument; production profiles, `STT_HOTWORDS`, `run-local.sh`, VAD, references and scoring are unchanged. No `initial_prompt` or language detection is introduced.

From WSL2, validate and then manually run the candidate:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"

uv run meeting-copilot-stt-benchmark run \
  --manifest data/stt_benchmark_ru/manifest.jsonl \
  --output data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru-hotwords.json \
  --model large-v3-turbo --device cuda --compute-type int8_float16 --language ru \
  --hotwords "FastAPI PostgreSQL SQLite Alembic SQLAlchemy asyncpg pgvector endpoint service backend background task Docker Compose" \
  --dry-run

HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- meeting-copilot-stt-benchmark run \
  --manifest data/stt_benchmark_ru/manifest.jsonl \
  --output data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru-hotwords.json \
  --model large-v3-turbo --device cuda --compute-type int8_float16 --language ru \
  --hotwords "FastAPI PostgreSQL SQLite Alembic SQLAlchemy asyncpg pgvector endpoint service backend background task Docker Compose"
```

The model must already be cached for the offline command. Beam size remains 1; `condition_on_previous_text` and `vad_filter` remain false. The benchmark never reads hotwords from the production environment. The exact hint string is recorded in the candidate JSON. Existing results are not overwritten without an explicit flag.

Create the direct comparison from saved reports, without inference:

```bash
uv run meeting-copilot-stt-benchmark compare \
  data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru.json \
  data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru-hotwords.json \
  --hotword-ab \
  --output data/stt_benchmark_ru/results/russian-hotword-ab.json \
  | tee data/stt_benchmark_ru/results/russian-hotword-ab.txt
```

The A/B guard requires exactly two reports in baseline/candidate order, no baseline hotwords, a non-empty candidate hint, identical other inference configuration, and matching sample IDs, category counts, references, normalized references, source/expectations, audio duration and expected technical terms. An older baseline without a `hotwords` field is treated as no hotwords. Do not modify/reconvert WAVs between runs: saved reports cannot prove byte identity of the original audio.

The report contains both overall WER/CER and technical recall, baseline/candidate metrics for each category, raw hypotheses for every sample, recovered terms (baseline miss → candidate match), and regressed terms (baseline match → candidate miss). Alembic, pgvector, FastAPI and service are explicitly highlighted with both match states wherever expected. The `ru_code` category remains the English terminology retention measure; Cyrillic spellings/translations count as misses under the unchanged scorer.

Send back the candidate JSON plus `russian-hotword-ab.json` and `russian-hotword-ab.txt`. Review recoveries and regressions before any production change or commit. No real inference is executed by deterministic tests.
