# Milestone 14A: domain terminology STT benchmark

This is the measurement-only English/Russian A/B test for a narrow project glossary. Prior M12 testing found that a broad English hotword list helped some terms but degraded Russian transcription, including unwanted English translation. A narrower `Alembic pgvector FastAPI` hint improved Russian term recall in that test. Recent `access token`/`backend` misses motivated measuring a small fixed glossary against both terminology utterances and ordinary meeting speech. The benchmark itself does not change production STT settings. Its completed result supports the later [local-HQ live pilot](stt_terminology_live_pilot.md).

## Measured result

The completed 46-utterance benchmark classified CORE as **STRONG WIN**. English normalized terminology recall rose from **0.5238 to 0.7619**; Russian rose from **0.4762 to 0.8095**. Control glossary hallucinations remained **0 → 0**. Russian control WER was unchanged, English control WER increased slightly, no broad Russian-to-English translation regression was observed, and latency change was not meaningful. The saved report remains in the ignored local `backend/data/stt_terminology_benchmark/results/` directory and is not changed by this checkpoint.

## Corpus and recording

The tracked [manifest](../backend/data/stt_terminology_benchmark/manifest.jsonl) has 16 terminology and 7 control utterances per language. Record each phrase **as written**, including the English identifiers in Russian sentences, to the corresponding `wav/<ID>.wav` below. These are manual microphone recordings; no audio is synthesized or bundled. Use mono 16 kHz, 16-bit PCM WAV, as in the existing STT benchmark. The `wav/` and `results/` directories are ignored by Git. Keep the same WAV files for both configurations, without reconversion between runs. A natural conversational delivery is more useful than reading identifiers in isolation. The manifest text is the scoring reference; if spoken wording differs, rerecord rather than silently changing the reference after seeing results.

Each path below is relative to `backend/data/stt_terminology_benchmark/`. The CLI validates all selected WAVs before loading a model.

### English terminology

| WAV | Exact phrase |
|---|---|
| `wav/en_term_01.wav` | We need to know how long the access token lives. |
| `wav/en_term_02.wav` | How do we check that the backend is alive? |
| `wav/en_term_03.wav` | The refresh token remains valid for seven days. |
| `wav/en_term_04.wav` | Run the migrations with Alembic. |
| `wav/en_term_05.wav` | We use pgvector for vector search. |
| `wav/en_term_06.wav` | The backend is built with FastAPI. |
| `wav/en_term_07.wav` | Uploaded files are stored in MinIO. |
| `wav/en_term_08.wav` | Celery runs the background jobs and Redis is the broker. |
| `wav/en_term_09.wav` | The services run locally with Docker Compose. |
| `wav/en_term_10.wav` | The frontend should show the upload status before we continue. |
| `wav/en_term_11.wav` | Please check the PostgreSQL connection after the restart. |
| `wav/en_term_12.wav` | The backend should refresh the access token before it expires. |
| `wav/en_term_13.wav` | We can inspect the Redis queue while Celery is working. |
| `wav/en_term_14.wav` | The frontend calls FastAPI after the user signs in. |
| `wav/en_term_15.wav` | Please rotate the refresh token after the account reset. |
| `wav/en_term_16.wav` | MinIO keeps the uploaded files for this project. |

### English controls

| WAV | Exact phrase |
|---|---|
| `wav/en_control_01.wav` | We should discuss this after lunch. |
| `wav/en_control_02.wav` | Let's come back to this tomorrow. |
| `wav/en_control_03.wav` | I'm not sure this is the right solution. |
| `wav/en_control_04.wav` | We need to check the requirements first. |
| `wav/en_control_05.wav` | Could you send the notes before the next meeting? |
| `wav/en_control_06.wav` | The timeline looks reasonable to me. |
| `wav/en_control_07.wav` | We can decide after everyone has reviewed the proposal. |

### Russian terminology

| WAV | Exact phrase |
|---|---|
| `wav/ru_term_01.wav` | Нужно понять сколько живёт access token. |
| `wav/ru_term_02.wav` | Как проверить что backend жив? |
| `wav/ru_term_03.wav` | Refresh token действует семь дней. |
| `wav/ru_term_04.wav` | Миграции запускаются через Alembic. |
| `wav/ru_term_05.wav` | Мы используем pgvector для векторного поиска. |
| `wav/ru_term_06.wav` | Backend написан на FastAPI. |
| `wav/ru_term_07.wav` | Файлы хранятся в MinIO. |
| `wav/ru_term_08.wav` | Фоновые задачи выполняет Celery, а Redis используется как брокер. |
| `wav/ru_term_09.wav` | Локально сервисы запускаются через Docker Compose. |
| `wav/ru_term_10.wav` | Frontend должен показать статус загрузки файла. |
| `wav/ru_term_11.wav` | После перезапуска проверьте соединение с PostgreSQL. |
| `wav/ru_term_12.wav` | Backend обновляет access token до истечения срока. |
| `wav/ru_term_13.wav` | Давайте проверим очередь Redis пока работает Celery. |
| `wav/ru_term_14.wav` | Frontend обращается к FastAPI после входа пользователя. |
| `wav/ru_term_15.wav` | После смены пароля нужно обновить refresh token. |
| `wav/ru_term_16.wav` | В MinIO лежат загруженные документы. |

### Russian controls

| WAV | Exact phrase |
|---|---|
| `wav/ru_control_01.wav` | Нам нужно обсудить это после обеда. |
| `wav/ru_control_02.wav` | Давайте вернёмся к этому вопросу завтра. |
| `wav/ru_control_03.wav` | Я не уверен, что это хорошее решение. |
| `wav/ru_control_04.wav` | Нужно сначала проверить требования. |
| `wav/ru_control_05.wav` | Отправьте пожалуйста заметки до следующей встречи. |
| `wav/ru_control_06.wav` | По срокам это выглядит разумно. |
| `wav/ru_control_07.wav` | Мы решим после того как все изучат предложение. |

## Fixed configurations

The CORE set is exactly `backend`, `frontend`, `access token`, `refresh token`, `Alembic`, `pgvector`, `FastAPI`, `PostgreSQL`, `Docker Compose`, `Celery`, `Redis`, `MinIO`. No generic terms, synonyms, or translations are generated. The deterministic builder passes this **single string** as faster-whisper's `hotwords` argument:

```text
backend frontend access token refresh token Alembic pgvector FastAPI PostgreSQL Docker Compose Celery Redis MinIO
```

BASELINE passes no hotwords argument. `--profile local_hq` selects the current high-quality English `cuda` profile (`distil-large-v3.5`, CUDA, `int8_float16`, language `en`) and Russian `cuda_ru` profile (`large-v3-turbo`, CUDA, `int8_float16`, language `ru`). Each language's baseline/core runs use the same model, device, compute type, language, beam size 1, VAD disabled, and `condition_on_previous_text=false`; only hotwords differ. `--profile cuda` or `cuda_ru` is accepted for a single matching language. The benchmark reuses the existing faster-whisper benchmark runner; it does not read production `STT_HOTWORDS`.

## Run manually after recording

From WSL2 Ubuntu, use the backend environment on the Linux filesystem. The GPU wrapper discovers the installed CUDA libraries. `HF_HUB_OFFLINE=1` requires both model weights to be cached already; prepare the existing backend GPU environment first if necessary. `--help` and `--dry-run` do not load a model, and dry-run lists missing WAVs without writing reports.

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
uv run meeting-copilot-stt-terminology-benchmark \
  --manifest data/stt_terminology_benchmark/manifest.jsonl \
  --language all --profile local_hq \
  --output-dir data/stt_terminology_benchmark/results \
  --mode both --dry-run
```

Run either single mode into its own directory to preserve both reports. The **combined** run creates the canonical A/B report in `results/`. Do not alter the recordings or manifest between commands. Existing output is protected unless `--overwrite` is explicitly supplied.

```bash
# Baseline only
HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- meeting-copilot-stt-terminology-benchmark \
  --manifest data/stt_terminology_benchmark/manifest.jsonl \
  --language all --profile local_hq \
  --output-dir data/stt_terminology_benchmark/results/baseline \
  --mode baseline

# Core glossary only
HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- meeting-copilot-stt-terminology-benchmark \
  --manifest data/stt_terminology_benchmark/manifest.jsonl \
  --language all --profile local_hq \
  --output-dir data/stt_terminology_benchmark/results/core \
  --mode core

# Combined A/B and decision
HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- meeting-copilot-stt-terminology-benchmark \
  --manifest data/stt_terminology_benchmark/manifest.jsonl \
  --language all --profile local_hq \
  --output-dir data/stt_terminology_benchmark/results \
  --mode both
```

The combined output is `backend/data/stt_terminology_benchmark/results/stt_terminology_benchmark.json`, `.csv`, and `_report.md`. The JSON preserves full per-utterance metrics and configurations; CSV contains the comparison table; Markdown contains language and term summaries, per-utterance rows, and interesting failures. Single-mode reports deliberately say `not_evaluated` because they cannot establish an A/B decision.

## Scoring and review

WER/CER use the existing benchmark scorer. Term matching is separate from WER/CER: exact recall requires the reference term's written surface (including case); normalized recall applies Unicode NFKC, case folding, `ё` to `е`, and punctuation-to-space normalization. Only `Fast API` is an allowed alias for `FastAPI`. Whole token sequences must match, so `Axis Token` and `excess token` do **not** match `access token`. No translations or fuzzy semantic matches count. Precision is normalized expected matches divided by all expected matches plus unexpected glossary terms. Term substitutions and deletions use token alignment for missed targets. A control hallucination is any glossary term appearing in a control transcript.

Metrics are aggregated per language and overall, with per-term expected/matched counts, WER/CER for all utterances and controls, missed-term substitutions/deletions, control hallucinations, and median/p95 real-time factor (RTF). The report shows core-minus-baseline deltas. A relative median RTF change of at least 10% is marked meaningful for review but does not by itself decide glossary safety.

The deterministic decision policy is deliberately conservative:

- `unsafe`: any glossary term hallucinated in a control utterance; a **new** possible Russian-to-English translation; or language-level control WER/CER increasing by at least 0.30/0.15 respectively.
- `strong_win`: normalized recall increases by at least 0.05, with no control WER/CER increase of at least 0.05/0.03, no target term lost, and none of the unsafe conditions.
- `mixed`: normalized recall increases but there is a smaller control regression, lost term, or unexpected glossary term.
- `no_benefit`: the remaining measured outcomes.

Per-utterance flags highlight control WER/CER increases of at least 0.15/0.08, large WER increases of at least 0.25, new unexpected terms, lost target terms, and possible Russian-to-English translation. The language-switch detector is a heuristic: it flags a Russian reference with substantial Cyrillic content when its transcript has at least three Latin words and very little Cyrillic. Review the transcripts directly for ordinary-word substitution and naturalness; those are not fully captured by automated metrics. The interesting-failures section calls out missed `access token`, `backend`, `Docker Compose`, `pgvector`, `FastAPI`, plus flagged hallucinations and translation.

Each glossary term receives a measurement-only recommendation: `keep` when CORE newly recovers it without a loss or spurious occurrence; `remove` when it appears spuriously or losses outnumber gains; otherwise `uncertain`. These labels do not enable or remove terms in production.

## Backlog: Milestone 14B

Semantic Transcript Recovery remains future work: keep the raw transcript immutable → optionally derive a repaired semantic representation → conditionally re-run retrieval only when meaning materially changes. It is not part of this benchmark.
