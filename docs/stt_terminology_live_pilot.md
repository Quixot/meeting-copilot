# Milestone 14A.2: local-HQ terminology live pilot

The completed 46-utterance [M14A benchmark](stt_terminology_benchmark.md) classified its fixed CORE glossary as **strong win**. Normalized term recall rose from 0.5238 to 0.7619 in English and from 0.4762 to 0.8095 in Russian. Neither mode hallucinated a glossary term in the controls. Russian control WER was unchanged; English control WER rose slightly, from 0.0755 to 0.0943. No broad Russian-to-English translation regression was observed, and latency change was not meaningful. These controlled results supported the completed manual live pilot; the glossary is not a global or final STT default.

`scripts/run-local.sh` now supplies the exact measured CORE string to faster-whisper for local high-quality `STT_PROFILE=cuda` and `STT_PROFILE=cuda_ru` launches **only when `STT_HOTWORDS` is unset**:

```text
backend frontend access token refresh token Alembic pgvector FastAPI PostgreSQL Docker Compose Celery Redis MinIO
```

This order comes from one shared Python constant also used by the benchmark. The launcher reports whether hotwords are absent, explicitly configured, explicitly disabled with an empty string, or set to the local-HQ CORE default. It does not print arbitrary explicit hotword values. The backend's portable `cpu` profile still has no default hotwords. Model, compute type, language, beam size, VAD, temperature, and TranscriptQualityGate settings are unchanged.

Launcher precedence remains **exported environment > trusted `.env.local` > local default**. Set `STT_HOTWORDS=""` either in the exported environment or `.env.local` to disable the CORE default for a no-hotwords CUDA run. A nonempty explicit value wins exactly; the launcher does not expand, translate, or generate terms. Broad/generated lists, KB-derived terms, Skills-derived terms, and automatic vocabulary extraction are outside this pilot.

## Manual live validation

Start Docker Desktop and LM Studio as in the main README. Then use one of these commands from WSL2; the native Windows desktop is started separately using the existing desktop command. Do not start a real meeting automatically.

```bash
cd /mnt/c/dev/meeting-copilot
STT_PROFILE=cuda_ru ./scripts/run-local.sh
```

```bash
cd /mnt/c/dev/meeting-copilot
STT_PROFILE=cuda ./scripts/run-local.sh
```

If `.env.local` currently sets `STT_HOTWORDS`, remove or comment that line to use the CORE default. To force the no-hotwords comparison while keeping the same profile, use `STT_PROFILE=cuda_ru STT_HOTWORDS="" ./scripts/run-local.sh` or the analogous `cuda` command. An exported value overrides `.env.local` even when it is empty.

Test the following exact live phrases, then inspect **raw transcript**, **Relevant Context**, **Suggestion**, and whether each technical term survived STT. Do not infer an end-to-end pass from WER alone.

| Language | Phrase |
|---|---|
| RU | Нужно понять сколько живёт access token. |
| RU | Как проверить что backend жив? |
| RU | Backend написан на FastAPI. |
| RU | Frontend обращается к FastAPI после входа пользователя. |
| RU | Давайте проверим очередь Redis пока работает Celery. |
| EN | How do we check that the backend is alive? |
| EN | The backend is built with FastAPI. |
| EN | Celery runs the background jobs and Redis is the broker. |

## Observed live result

The following observations are from manual live validation, separate from the fixed benchmark:

| Language | Observation | Result |
|---|---|---|
| RU | `access token` | Survived STT; Relevant Context grounded in ORION-07. |
| RU | Backend-health question | Survived STT; Relevant Context grounded in ORION-09. |
| RU | `Backend написан на FastAPI` | Survived STT; retrieved ORION-04. |
| RU | Redis/Celery sentence | Both terms survived STT; E5 retrieved the correct candidate at Top-1. BGE rejected it (see below). |
| EN | `The backend is built with FastAPI` | Survived STT; retrieved ORION-04. |
| EN | Celery/Redis sentence | Both terms survived STT; retrieved ORION-08. |

Residual STT misses remain: Russian `frontend` was transcribed as **“Content”**, and English `backend` as **“pecan”** in the tested utterances. Earlier measured misses also show context sensitivity. Terminology recognition is not solved.

The RU Redis/Celery case is a **relevance false negative**, not an STT or candidate-retrieval miss. STT preserved both terms and E5 ranked the correct candidate first, but BGE scored it approximately **-2.0987** against the unchanged **-1.8** threshold, leaving Relevant Context empty. Retain this as a future held-out relevance-calibration case; do not lower the threshold based on this one observation.

When Relevant Context is present for a statement such as “The backend is built with FastAPI” and Suggestions returns “No suggestion for this moment,” that is expected silence rather than a pipeline failure. This pilot changes no E5 retrieval, BGE relevance, Suggestions, Skills, frontend, or database behavior.

## Backlog after M14A

- **M14B — Semantic Transcript Recovery:** keep the raw transcript immutable; store any repaired semantic representation separately; require a strict repair contract with no factual completion; project vocabulary may assist repair.
- **M14C — Conditional Semantic Re-retrieval:** when repair materially changes meaning, invalidate prior retrieval and rerun E5 followed by BGE.
- **M14D — Raw vs repaired transcript UX:** show both representations with clear provenance.
- Retain held-out relevance calibration, including the RU Redis/Celery false negative at approximately -2.0987; broader E5 candidate-recall work; and the shutdown semaphore warning if it is reproducible.

None of these backlog items is implemented in M14A.

## Status after M14B

[M14B and M14B.1](transcript_repair.md) completed a text-only guarded repair evaluation. The first GPT-OSS run was **UNSAFE** (3/6 repairs, 11/11 preservation, one unsupported addition, one wrong semantic change). After deterministic application-side validation, the second run was **MIXED** (4/6 repairs, 11/11 preservation, zero effective unsupported additions or wrong semantic changes, one unsafe proposal blocked). Repair remains outside live meetings. M14C conditional re-retrieval and M14D provenance UI remain future work.
