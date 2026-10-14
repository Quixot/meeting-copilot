# Milestone 12G: isolated BGE versus multilingual E5

This extends the 12F experiment with a separate **in-memory** path. It reads the
same 12 ORION source files and unchanged 14-pair EN/RU manifest. Both models embed
the same texts afresh in their own vector space; **no PostgreSQL connection,
stored vectors, ingestion, deletion, or migration is used**. Production remains
`BAAI/bge-small-en-v1.5` and has no new threshold.

## Encoding policies

- BGE: production's `Represent this sentence for searching relevant passages: `
  query prefix, plain document text, normalized vectors.
- E5: `query: ` for EN and RU queries; `passage: ` for English documents;
  normalized vectors. These prefixes are required by the
  [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small).
  Its published size is 384, but the benchmark verifies actual encoded dimensions
  against the loaded model and query vectors rather than assuming a dimension.

All TXT sources go through the existing production `chunk_units` whitespace
normalization, without changing its parameters. Each source must remain one
semantic chunk. Raw source SHA-256s and manifest SHA-256 are recorded and checked
for comparison. Query prefixes are applied explicitly; implicit model prompts
are disabled to avoid accidental double-prefixing. CPU is selected explicitly.

## Explicit cache setup (manual)

Do not run this download as part of tests. If E5 is not already cached:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
uv run meeting-copilot-models download \
  --model-id intfloat/multilingual-e5-small \
  --destination "$HOME/.meeting-copilot/models/multilingual-e5-small"
```

## Model-free corpus smoke check

```bash
uv run meeting-copilot-embedding-comparison --dry-run
```

## Real BGE vs E5 run (manual only)

Use complete local snapshots for the indicated models:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
HF_HUB_OFFLINE=1 uv run meeting-copilot-embedding-comparison \
  --manifest data/retrieval_benchmark/manifest.jsonl \
  --corpus-dir ../docs/orion_retrieval_kb_12_files \
  --bge-model-path "$HOME/.meeting-copilot/models/bge-small-en-v1.5" \
  --e5-model-path "$HOME/.meeting-copilot/models/multilingual-e5-small" \
  --output-dir data/retrieval_benchmark/results
```

Without local paths the CLI uses model IDs/cache with `local_files_only=True`.
Only explicitly passing `--allow-download` allows missing model-ID snapshots to
download. Local paths always use local-only loading. Logs identify model/source;
reports record actual dimensions, encoding policy, runtime versions, load time,
passage encoding time, and per-query latency. Supplying a local path is an explicit
assertion that its snapshot belongs to the indicated model.

## Outputs and interpretation

Generated, ignored outputs:

```text
backend/data/retrieval_benchmark/results/
  bge-small-en-v1.5_comparison.json
  bge-small-en-v1.5_comparison.csv
  bge-small-en-v1.5_comparison.md
  multilingual-e5-small_comparison.json
  multilingual-e5-small_comparison.csv
  multilingual-e5-small_comparison.md
  embedding_model_comparison.md
```

Existing outputs are never overwritten; use another output directory for reruns.
12F `*_results.*`/`*_report.md` files remain untouched. Rerun BGE in memory for the
paired comparison; do not combine 12F's conditional Top-3 rank statistics with
12G's complete expected ranks. Filename ascending is the deterministic tie-break
here; 12F's database ID/chunk-index tie ordering remains unchanged.

For each language, all positive queries contribute to Top-1, Top-3, mean/median
rank, MRR (mean of individual reciprocal ranks), and relevant similarity summaries,
including expected documents outside Top-3. JSON and CSV include all 12 ranks.
EN/RU pair consistency and average absolute expected-rank difference are reported.
Negative queries have no expected rank or reciprocal rank; their Top-3 and maximum
Top-1 similarities remain visible. The threshold midpoint is **report-only** and
uses full-rank relevant scores; overlap means no supported global threshold.

The final report shows model/language metrics side by side, deltas, full-rank
diagnostics, and a corpus-local recommendation. Its explicitly disclosed 'strong
candidate' guidance is RU Top-3 >=90%, RU Top-1 gain >=25 percentage points,
better RU MRR and mean rank, at most one EN Top-1 miss lost and no EN Top-3 loss.
This is not automatic production selection. Absolute cosine scales differ by
model (E5's model card explicitly notes high score concentration); compare rank
quality and recall, not cross-model score magnitude. No universal multilingual
superiority can be claimed from this small synthetic corpus.
