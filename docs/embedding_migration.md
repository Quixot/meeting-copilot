# Milestone 12H: explicit production KB migration to multilingual E5

Production defaults to `intfloat/multilingual-e5-small`: 384-dimensional normalized
vectors, `query: ` for queries (including Russian), and `passage: ` for documents.
One typed profile controls both paths, local source, and normalization. No new
similarity threshold, ranker, chunking, STT/VAD, Suggestions, or UI changes apply.

## Operator sequence (manual; not run during implementation)

1. Stop **all** backend processes and any KB ingestion/re-embedding tools. Back up
   the database using your normal PostgreSQL backup process. Leave PostgreSQL up.
2. Ensure the complete E5 snapshot exists on native WSL storage. If not, explicitly
   download it with `uv run meeting-copilot-models download --model-id
   intfloat/multilingual-e5-small --destination
   "$HOME/.meeting-copilot/models/multilingual-e5-small"` from `backend/`.
3. In WSL, select the **same database** used by the backend, and run:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
# Export DATABASE_URL here if it differs from the standard local development DB.
export EMBEDDING_MODEL_ID=intfloat/multilingual-e5-small
export EMBEDDING_MODEL_PATH="$HOME/.meeting-copilot/models/multilingual-e5-small"
export EMBEDDING_MODEL_LOCAL_ONLY=true
HF_HUB_OFFLINE=1 uv run meeting-copilot-kb-reembed --confirm
```

The CLI does **not** source `.env.local`. It requires explicit `--confirm`; progress
reports document/chunk counts, selected model/dimensions, computed batches, and
the final atomic commit. Local-only missing snapshots and invalid vector dimensions
fail clearly. Never point E5 configuration at a BGE snapshot: explicit local paths
are an operator assertion of model identity, not proof based on equal dimensions.

4. Update old `.env.local`/shell overrides to match the three E5 variables above.
   In the same exported shell, start the backend:

```bash
cd /mnt/c/dev/meeting-copilot
./scripts/run-local.sh
```

The launcher defaults to E5 and its native-WSL snapshot path but respects explicit
overrides. Startup logs show model, dimension, source/path, prefixes and normalization,
not document/query content. Warmup may initialize the model but **never** indexes
or re-embeds chunks. There is no automatic model/hardware fallback.

5. Use the existing native Windows desktop (`scripts\run-desktop.cmd`). In KB Search,
   try EN and RU queries related to the documents actually in the KB, for example
   `When should schema migrations run?` / `Когда нужно запускать миграции схемы?`
   for ORION migration content. Verify filename/provenance, results, and cosine
   similarities. Ingest a small document and confirm it can be found in both languages.
6. Run an ordinary live meeting smoke test: EN and RU transcripts should retrieve
   relevant KB content, with unchanged transcript, context and suggestion delivery.
   Select the existing English/Russian STT profile explicitly as appropriate.

## Atomicity, identity and concurrency

No schema migration is needed: existing chunk JSON metadata receives
`embedding_model` and `embedding_space`. The latter is a deterministic fingerprint
of model ID, dimension, query/document prefixes and normalization—not local path.
Untagged legacy rows are **unknown**, not assumed to be safe BGE or E5 vectors.

Search checks every chunk's identity before query embedding; mismatches fail
clearly (HTTP KB search returns 409 with instructions). Ingestion rejects a mixed
space instead of adding E5 vectors to BGE chunks. An empty KB can be ingested directly.
All sources, including automatic meeting retrieval, use the same guard.

The explicit CLI locks `document_chunks` with ACCESS EXCLUSIVE for its transaction,
loads stored texts without re-extracting/re-chunking, computes/validates every vector
in bounded model batches, then updates **only vectors and their identity metadata**.
Document/chunk IDs, hashes, status, stored text/provenance and original files remain
unchanged. Unrelated metadata is preserved. All vectors are buffered in memory:
this intentionally simple strategy suits the current small KB.

No UPDATE occurs before all model batches succeed. Embedding failure, invalid
dimensions, cancellation or database failure rolls the transaction back; no partial
BGE/E5 mixture is committed. Other KB operations block on the table lock, so stop the
backend first. Normal ingestion serializes its commit/check using SHARE ROW EXCLUSIVE;
search's identity check holds ACCESS SHARE through its transaction, preventing a
re-embedding commit between validation and search. The guard scans metadata for
correctness; no ANN/index tuning or background jobs are introduced.

## Rollback to BGE

Simply changing the model is **not** a valid rollback, despite matching dimensions.
Stop all backends and run the same atomic replacement with BGE:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
export EMBEDDING_MODEL_ID=BAAI/bge-small-en-v1.5
export EMBEDDING_MODEL_PATH="$HOME/.meeting-copilot/models/bge-small-en-v1.5"
export EMBEDDING_MODEL_LOCAL_ONLY=true
HF_HUB_OFFLINE=1 uv run meeting-copilot-kb-reembed --confirm
cd ..
./scripts/run-local.sh
```

Keep these BGE overrides in `.env.local` for later restarts. BGE restores its original
query instruction and plain passages. If re-embedding fails before commit, old vectors
and tags remain intact; restart only with the matching profile. Previously untagged
legacy rows still require a successful explicit rebuild. A verified database backup
is another rollback option, but restored legacy rows will still fail the new guard
until explicitly re-embedded/tagged with the selected model.

12F/12G benchmark reports remain untouched. The in-memory 12G comparison still works
without a database. Historical 12F BGE/DB runs now require an explicitly BGE-selected,
BGE-rebuilt/tagged isolated corpus; never query E5 database vectors with BGE queries.
