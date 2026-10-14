# Isolated English/Russian retrieval benchmark

For the separate, database-free BGE/E5 full-rank comparison, see
[Milestone 12G](embedding_model_comparison.md). The 12F command and outputs remain
unchanged.

This measurement-only CLI calls the existing `RetrievalService.search` once per
query, with limit 3. It reuses normalized BGE embeddings, the production English
query instruction (also for Russian queries), pgvector cosine distance ranking,
and deterministic tie ordering. Reported values are **cosine similarity = 1 -
cosine distance**, higher is better, not probabilities. No production filters,
thresholds, chunking, or model changes are made.

The tracked manifest has 14 paired queries: 12 positive and two negative, producing
28 independent searches. There is no transcript, meeting history, STT, VAD,
Suggestions, or inference-provider initialization. Embeddings are loaded only
when explicitly running the real benchmark; deterministic tests use fake results.

## Manual real run (WSL2)

Use the same database and complete local BGE snapshot used by the backend. The
command does not source `.env.local`; export the backend's DATABASE_URL if it is
not the standard development URL. Never put credentials in committed reports.

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
export EMBEDDING_MODEL_ID=BAAI/bge-small-en-v1.5
export EMBEDDING_MODEL_PATH="$HOME/.meeting-copilot/models/bge-small-en-v1.5"
export EMBEDDING_MODEL_LOCAL_ONLY=true
HF_HUB_OFFLINE=1 uv run meeting-copilot-retrieval-benchmark \
  --manifest data/retrieval_benchmark/manifest.jsonl \
  --output-dir data/retrieval_benchmark/results
```

The database must already contain exactly one ready indexed copy of each of the
12 ORION documents, with no unrelated ready documents. The CLI checks this before
loading the model and fails clearly otherwise. It never ingests/deletes/resets
data or runs migrations. All queries use a repeatable-read, read-only transaction
to keep the corpus stable. Document SHA-256s and chunk counts are recorded. Any
manual destructive setup belongs only in an isolated database ending in `_test`;
this CLI performs no such setup.

Output: readable console/Markdown report, JSON with configuration/corpus/query
provenance and metrics, and CSV with per-query ranks and similarities. Generated
results are ignored by Git. Existing outputs are not overwritten; use a new output
directory for another run. First query latency includes cold model initialization.

Positive accuracy/recall denominators include all 12 questions per language.
Mean expected rank and score distributions are conditional on finding the expected
document in Top-3 (best matching chunk if multiple). Missing results are counted as
misses, never rank zero. Negative questions are excluded from accuracy/recall and
reported individually with their complete Top-3.

The threshold analysis compares the lowest found relevant similarity against the
highest negative Top-1 similarity across both languages. A midpoint is reported
only for strictly separated, complete observations; overlap/equality or missing
observations do not support a global threshold. This tiny synthetic corpus cannot
establish general multilingual adequacy or justify production threshold changes.

Review JSON/CSV/Markdown results before selecting any next experiment. No real
model run is performed automatically by the test suite.

After Milestone 12H, production defaults to E5. This historical BGE/DB benchmark
requires an explicitly BGE-selected and BGE-rebuilt/tagged corpus; mismatches and
untagged legacy vectors are rejected. Do not rebuild the development KB just to
repeat this measurement: use the database-free 12G comparison or a separate isolated
`*_test` database. Existing measured report files remain unchanged.
