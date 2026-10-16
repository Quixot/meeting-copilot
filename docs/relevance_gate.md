# Live retrieval relevance gate (13B semantics, 13E BGE model)

The live context coordinator now runs:

```text
meaningful M15C retrieval query (current, plus previous only for a v1 reference)
  -> multilingual E5 / pgvector Top-5 (candidate generation)
  -> CPU BGE CrossEncoder: one batch of query/chunk pairs
  -> keep raw relevance logit >= configured threshold
  -> retain E5 order, truncate to at most 3 survivors
  -> context.updated -> existing Suggestions coordinator
```

E5 cosine similarity answers approximately “which chunks are nearest?” The
cross-encoder addresses “does this chunk address this query?” It is **not** a
reranker here. Similarity remains E5 cosine similarity in every existing result
and API payload; no frontend or domain-schema changes are needed. Raw relevance
scores are used internally/logged, never substituted for similarity.
The standalone `POST /api/knowledge/search` endpoint remains raw semantic search
with its existing limit/defaults and vector-space guard.
`RETRIEVAL_QUERY_STRATEGY=current_rolling` is an explicit rollback option for
meeting retrieval; it does not change this relevance gate or the Search API.

## Explicit configuration

Portable backend/test defaults keep `RELEVANCE_ENABLED=false`. The high-quality
WSL local launcher and `.env.local.example` enable the following:

```bash
RELEVANCE_ENABLED=true
RELEVANCE_MODEL_ID=BAAI/bge-reranker-v2-m3
RELEVANCE_MODEL_PATH="$HOME/.meeting-copilot/models/bge-reranker-v2-m3"
RELEVANCE_MODEL_LOCAL_ONLY=true
RELEVANCE_DEVICE=cpu
RELEVANCE_THRESHOLD=-1.8
RELEVANCE_CANDIDATE_K=5
RELEVANCE_MAX_CONTEXT=3
```

The configuration validates `candidate_k >= max_context >= 1`, finite thresholds,
CPU-only execution, the supported model identity, and offline-only runtime loading.
`RELEVANCE_MODEL_LOCAL_ONLY=false` is deliberately rejected: cache/download the model
explicitly rather than permitting a network request in a meeting. A blank model path
uses the model ID against local cache only. There is no automatic model/device fallback.

BGE was selected for EN/RU relevance quality, not latency. In the frozen-model
bake-off, it was the only successfully evaluated model to meet the relevance-model
policy in both languages. The observed same-set feasible threshold interval was
`(-1.9590712785720825, -1.5089558362960815]`; `-1.8` is the **provisional local
operating point**, not a production-final calibration. The small
synthetic/live-style benchmark requires later held-out, realistic-KB validation.
Scores are raw, model-specific logits, **not probabilities**. RU P06's expected
ORION-08 was outside E5 Top-5, so that miss is a candidate-generation problem,
separate from BGE filtering.

## Lifecycle, failures, and diagnostics

One process-shared lazy model service is passed into all session retrievers. Model
loading and inference run in `asyncio.to_thread`, serialized by a worker-owned
`threading.Lock`. Cancelling a session/generation does not stop native inference;
the worker retains the mutex until completion, so another session cannot enter
the same model concurrently. Cancelled/stale results are never emitted. Later
generations remain usable after model errors, and initialization failures can retry.

No candidates means no model call. No survivors is successful empty context.
When enabled, model-load errors, inference errors, invalid/nonfinite scores, or
wrong output counts fail **closed** for the cycle: `context.updated` has `results=[]`.
No E5 Top-3 fallback is fabricated. The existing suggestion layer receives only
that empty set and preserves its ordinary empty-context behavior (it can still
produce ungrounded questions/actions where allowed). Transcription continues.
Vector retrieval/database errors retain the existing recoverable `context.error`
behavior; this gate does not hide those errors.

INFO model-load logs identify model/source/device/threshold/candidate/max-context
and load time. Each scored operation logs candidate, accepted, total omitted and
below-threshold counts, threshold, raw min/max, and `inference_ms`. The latter is
end-to-end batch wait/load/inference latency, including queueing or first-use cold
initialization; subsequent warm operations show practical Top-5 latency. No query
or chunk text is included in these logs. Rejections include overflow beyond the
context cap; `below_threshold_count` distinguishes actual relevance rejection.
Errors include stack traces and fail-closed metadata. Raw WebSocket logging stays
suppressed.

After each successful batch, one INFO record per E5 candidate logs its 1-based
`candidate_index` in original E5 order, stable `document_id`, E5 `similarity`,
raw BGE `relevance_score`, `threshold`, and `accepted` (`score >= threshold`).
`accepted` describes the threshold decision; the final context still has a
three-chunk cap. Candidate records contain no query or document body text.

## Manual live validation (not run automatically)

Follow the [13E EN/RU checklist and result template](bge_live_validation.md). It
includes exact WSL launch commands, the native Windows desktop command, positive,
negative, and retrieval-miss cases. Do not upload, migrate, or re-embed KB data for
this validation. Standalone KB Search remains raw and is useful only to inspect
candidate generation, not as a test of the relevance gate.

## Immediate configuration rollback

Stop/restart the backend with the flag off (no code or DB changes):

```bash
RELEVANCE_ENABLED=false ./scripts/run-local.sh
```

Exported overrides win over `.env.local`. Disabling restores the previous live
Top-3 semantic retrieval path exactly; it neither loads nor invokes the relevance
model. Restart is required because configuration is resolved once per process.
