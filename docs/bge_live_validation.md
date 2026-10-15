# Milestone 13E: manual BGE EN/RU live validation

This is the repeatable manual runbook and the record of the completed 13E live
observations below. The closeout pass does not run a meeting, change production
database/vector data, migrate, re-embed, or download model weights.
Use an existing E5-indexed ORION KB and a complete local BGE snapshot at
`$HOME/.meeting-copilot/models/bge-reranker-v2-m3`. If the snapshot is missing,
prepare it explicitly before a later validation session; runtime loading is local-only.

## What this run checks

The live pipeline must retrieve E5 Top-5, score those five query/chunk pairs in one
CPU batch, retain raw BGE logits `>= -1.8`, preserve original E5 order, and return
at most three chunks. BGE is a relevance filter here, not a production reranker.
`similarity` remains E5 cosine; a BGE `relevance_score` is a separate raw logit,
not a probability. Standalone KB Search stays raw and does not apply this filter.

BGE was selected for quality rather than latency. The provisional `-1.8` threshold
lies in the small, same-set synthetic/live-style bake-off interval
`(-1.9590712785720825, -1.5089558362960815]`. It is **not production-final**;
later held-out and realistic-KB validation is required. The bake-off measured about
5.1 s load, 631 ms warm Top-5 median, 666 ms warm p95, and 2.7 GB RSS after
inference. Record observed load/resource behavior, but do not reject this validation
solely because a batch takes longer than the isolated bake-off measurement.

## Launch RU

Start the existing local prerequisites as usual. In WSL2 Ubuntu, run exactly:

```bash
cd /mnt/c/dev/meeting-copilot
HF_HUB_OFFLINE=1 \
RELEVANCE_ENABLED=true \
RELEVANCE_MODEL_ID=BAAI/bge-reranker-v2-m3 \
RELEVANCE_MODEL_PATH="$HOME/.meeting-copilot/models/bge-reranker-v2-m3" \
RELEVANCE_MODEL_LOCAL_ONLY=true \
RELEVANCE_DEVICE=cpu \
RELEVANCE_THRESHOLD=-1.8 \
RELEVANCE_CANDIDATE_K=5 \
RELEVANCE_MAX_CONTEXT=3 \
STT_PROFILE=cuda_ru \
STT_HOTWORDS="" \
./scripts/run-local.sh
```

Then launch the desktop natively in Windows PowerShell:

```powershell
& C:\dev\meeting-copilot\scripts\run-desktop.cmd
```

Use a fresh meeting for each case where practical. Stop both sources and restart,
or restart the meeting view, so the rolling transcript query does not include
earlier cases. Record the actual recognized transcript. If practical, inspect raw
Top-5 candidates with standalone KB Search using the **same effective query**;
mark the candidate set unknown if the live rolling query cannot be reproduced.
Raw KB Search results are candidate evidence, not evidence that the gate accepted them.
Keep backend relevance logs for each case: `model_id`, `candidate_count`,
`accepted_count`, `rejected_count`, `below_threshold_count`, `threshold`,
`inference_ms`, `min_score`, and `max_score`. The first model load should also log
its source/path, CPU device, and `load_ms`. Check that transcription and Suggestions
continue after empty context or a recoverable relevance failure.

## RU checklist

1. **Migrations:** “Нам нужно понять как запускать миграции отдельно от приложения.”
   ORION-02 survives; Relevant Context includes migrations; irrelevant candidates
   are filtered; the suggestion is grounded in ORION-02.
2. **Uploaded files:** “Где у нас хранятся загруженные файлы?” ORION-06 survives.
3. **Access token:** “Нужно понять сколько живёт access token.” ORION-07 survives.
   This is a critical hard case.
4. **Health:** “Как проверить что backend жив?” ORION-09 survives.
5. **Transcription model, no answer:** “Какая модель используется для английской
   транскрипции?” Irrelevant ORION chunks are rejected; Relevant Context is empty.
   Suggestions may still exist but must not claim a KB-grounded answer.
6. **Background jobs, benchmark retrieval miss:** “Что выполняет задачи, которые слишком
   тяжёлые для выполнения внутри HTTP-запроса?” Record the raw E5 Top-5 if
   practical. ORION-08 was outside Top-5 in the frozen benchmark, but a live run
   may differ. If absent, report an E5 candidate-generation miss separately, not
   a BGE failure. Do not require BGE to recover a chunk it never received.

## Launch EN

Stop the RU backend. Restart in WSL2 with the same BGE settings and English STT:

```bash
cd /mnt/c/dev/meeting-copilot
HF_HUB_OFFLINE=1 \
RELEVANCE_ENABLED=true \
RELEVANCE_MODEL_ID=BAAI/bge-reranker-v2-m3 \
RELEVANCE_MODEL_PATH="$HOME/.meeting-copilot/models/bge-reranker-v2-m3" \
RELEVANCE_MODEL_LOCAL_ONLY=true \
RELEVANCE_DEVICE=cpu \
RELEVANCE_THRESHOLD=-1.8 \
RELEVANCE_CANDIDATE_K=5 \
RELEVANCE_MAX_CONTEXT=3 \
STT_PROFILE=cuda \
STT_HOTWORDS="" \
./scripts/run-local.sh
```

Launch the desktop with the same native Windows command above if it is not already
running. Use a fresh meeting for each case.

1. **Migrations:** “We need to figure out how to run migrations separately from
   the application.” ORION-02 survives.
2. **Access token:** “We need to know how long the access token lives.” ORION-07
   survives.
3. **Quality gate, no answer:** “How does the transcript quality gate work?”
   Relevant Context is empty; Suggestions must not claim a KB-grounded answer.

## Recorded 13E live observations

These are the manually observed results supplied for closeout; this closeout pass
did not rerun live meetings. The observations reflect the recognized transcript
and production path, which can differ from the frozen benchmark queries.

### Russian

- **Migrations — pass:** “Нам нужно понять, как запускать миграции отдельно от
  приложения.” ORION-02 was accepted; aggregate `max_score=-1.6613` at
  `threshold=-1.8`.
- **Uploaded files — pass:** ORION-06 was accepted and a grounded suggestion was
  produced.
- **Access token — pass:** Recognized “нужно понять сколько живет Access Token”.
  E5 ranked ORION-07 first with cosine `similarity=0.8162404298782349`. BGE gave
  it raw `relevance_score=-1.025202751159668`, so it passed `-1.8`. The other
  four candidates scored approximately `-10` to `-11` and were rejected. The
  grounded answer stated access token 15 minutes and refresh token 7 days.
- **Transcription-model no-answer — pass:** “Какая модель используется для
  английской транскрипции?” produced `accepted_count=0`, `max_score=-5.6664`,
  and empty Relevant Context.
- **Background jobs — pass in this live run:** ORION-08 was retrieved and
  accepted; a grounded Celery/Redis answer was produced. Frozen RU P06 still
  places ORION-08 at E5 rank 6, outside Top-5. That controlled retrieval miss
  was not reproduced in this particular live run; the benchmark record is unchanged.
- **Backend health — not assessable as a relevance case:** STT severely corrupted
  the domain term “backend”. Track recognition separately rather than classifying
  the resulting behavior as a BGE failure.

### English

- **Migrations — pass:** ORION-02 was accepted.
- **Access token — pass:** STT produced “access token leaves” but retained enough
  intent for ORION-07 to be accepted; aggregate `max_score=+0.6039`.
- **Transcript-quality-gate no-answer — pass:** `accepted_count=0`,
  `max_score=-9.2988`, and empty Relevant Context.

### Production-path latency

Cold/first calls were roughly 3–4+ seconds with lazy loading. Subsequent
observed production-path relevance calls were roughly 1.4–1.5 seconds. The
isolated CPU bake-off p95 was substantially lower, about 0.66 seconds. These
measurements cover different paths; no latency optimization is part of this
checkpoint. Quality currently has priority over sub-second relevance latency.

## Result template

Copy this section into a separate validation record. For every case, preserve the
actual transcript and effective query if known. Record candidate order and cosine
similarity separately from any raw BGE relevance logits; do not substitute one
score for the other.

### 1. RU migrations

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 2. RU uploaded files

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 3. RU access token

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 4. RU health

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 5. RU transcription model negative

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 6. RU background jobs retrieval miss

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 7. EN migrations

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 8. EN access token

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

### 9. EN quality-gate negative

Transcript:
E5 candidates:
Relevant Context:
Suggestion:
Relevance log:

## Pass criteria and follow-up

All retrievable RU hard positives and both EN positives must survive filtering.
RU/EN no-answer cases must expose no irrelevant KB context. Verify cosine and
raw-logit meanings remain separate, BGE failure yields empty context rather than
unfiltered E5 candidates, and STT/Suggestions stay operational. Warm inference
should stay within seconds or sub-seconds rather than becoming pathological.
Report RU background jobs as a separate E5 Top-5 retrieval miss when ORION-08 is
absent. This validation does not establish a final threshold; use a held-out,
realistic KB set before final calibration.

## Deferred backlog

1. **STT domain terminology:** Improve recognition of terms such as “backend”
   and “access token”; observed variants included “Axis Token” and “excess token”.
2. **Semantic Transcript Recovery:** Explore an optional semantic repair step
   while keeping the raw transcript immutable, with conditional re-retrieval only
   when meaning materially changes. No implementation is included here.
3. **Candidate recall:** Investigate frozen RU P06, where ORION-08 is E5 rank 6
   and outside Top-5, independently of BGE relevance quality.
4. **Threshold calibration:** `-1.8` is provisional. A larger held-out,
   realistic-KB corpus is required before calling it calibrated.
5. **Score variation:** An earlier apparently similar RU access-token live run
   had a maximum near `-2.815`, versus ORION-07 at `-1.025` in the later
   instrumented run. Treat this as an observation, not an active bug unless it
   recurs. Candidate-level logs now support investigation.
6. **Shutdown warning:** A `multiprocessing.resource_tracker` warning about
   one leaked semaphore appeared after shutdown/restart. Investigate only if
   reproducible or growing.

Future relevance providers may include offline/private, token-free local BGE and
an optional paid remote proprietary API or LLM with potentially stronger reasoning.
The retrieval pipeline should not assume every provider exposes CrossEncoder logits.
This is a design note only; no remote provider or new abstraction is implemented.
