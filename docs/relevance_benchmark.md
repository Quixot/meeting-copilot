# Milestone 13A: CPU cross-encoder relevance / abstention experiment

Measurement only: no production imports of this CLI, database access, re-embedding,
search filtering, STT/VAD, Suggestions, UI, or chunking changes. Candidate model:
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. The
[model card](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
documents multilingual query/passage ranking. The installed Sentence Transformers
CrossEncoder API supports CPU and explicit identity activation. Actual model
initialization remains a manual compatibility check; errors stop the run, never
select a substitute model.

## Dataset and provenance

`backend/data/relevance_benchmark/manifest.jsonl` contains 84 labeled pair
specifications: 24 known positives (12 EN, 12 RU), 24 hard negatives taken from
the **saved actual E5** rank-2 results (rank-3 if rank-2 is the expected document),
and 36 no-answer candidate selectors (12 explicit no-answer questions × Top-3).
The query texts are exactly those supplied for this experiment. No-answer IDs
are language-local: N05 EN asks about cloud hosting; N05 RU asks about email.
They are not assumed to be translated counterparts.

No-answer retrieval has not been measured previously. Its rank selectors are
deliberately unresolved in the tracked recipe rather than guessing/randomly
labeling documents. An explicit real run uses the same CPU E5 in-memory embedding
adapter (`query: ` / `passage: `, normalized cosine) over the unchanged 12 ORION
sources to resolve these selectors. It saves a **concrete** `resolved_manifest.jsonl`
with filenames and labels for audit. All no-answer Top-3 candidates are labeled
false. No generation or document content is invented.

Positive candidate sets reuse the saved 12G E5 full rankings verbatim. The CLI
verifies original query text, expectations, model prefix policy, corpus hashes,
manifest hash, and actual hard-negative choices. Keep the existing ignored
`multilingual-e5-small_comparison.json` available. A fresh clone must obtain that
saved measurement or explicitly rerun 12G first; deterministic pytest does not
require the local real results.

## Manual setup and commands (WSL2)

Download/cache the cross-encoder only if needed; **do not run during tests**:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
uv run meeting-copilot-models download \
  --model-id cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
  --destination "$HOME/.meeting-copilot/models/mmarco-mMiniLMv2-L12-H384-v1"
```

Model-free validation (no imports of torch/Sentence Transformers):

```bash
uv run meeting-copilot-relevance-benchmark --help
uv run meeting-copilot-relevance-benchmark --dry-run
```

Real benchmark, manual only, using the previously cached E5 model too:

```bash
HF_HUB_OFFLINE=1 uv run meeting-copilot-relevance-benchmark \
  --e5-results data/retrieval_benchmark/results/multilingual-e5-small_comparison.json \
  --e5-model-path "$HOME/.meeting-copilot/models/multilingual-e5-small" \
  --model-path "$HOME/.meeting-copilot/models/mmarco-mMiniLMv2-L12-H384-v1" \
  --output-dir data/relevance_benchmark/results
```

Both models run on CPU. Local paths always load local-only. Without paths, model
IDs use local cache only unless `--allow-download` is explicitly passed. The CLI
does not read backend `.env.local`. Existing output directories must be empty;
use a different directory for a rerun. Prior 12F/12G reports are never overwritten.

## Measurements and interpretation

- **A — labeled pairs:** every pair is timed in its own prediction call. Scores
  are **raw single-output logits**: identity activation, no sigmoid/softmax, no
  calibrated probability claim. EN/RU and overall positive, hard-negative and
  no-answer distributions, ROC AUC (ties get half credit), and tie-grouped average
  precision (step-integral PR AUC) are reported.
- **B — reranking:** separately time each genuine batch of three; sort only E5
  Top-3 by cross-encoder scores, ties by filename. Report before/after Top-1,
  Top-3 and **MRR@3**, assigning zero reciprocal rank to expected documents absent
  from candidates. Such misses remain explicit. Q08 RU also gets a separate
  Top-5 diagnostic; its batch is not included in batch-of-3 latency statistics.
- **C — abstention:** each no-answer batch reports max, mean, and top-two
  cross-encoder score gap. Compare distributions with answer-present positive
  Top-3 batches. E5-Top-1 cross-encoder scores are recorded separately from the
  maximum after reranking. No production threshold is applied.

One explicit warmup pair is excluded from measured inference. Model load time
includes runtime imports; parameter count, local snapshot bytes (if a path is
given), CPU thread count, model length limit, versions, and source hashes are
recorded. Single-pair and batch-of-3 medians/p95 are **measured independently**,
not estimated by dividing one batch latency. Batch scores can differ slightly
from individual scores due to floating-point batching; the two modes retain their
own observations. Threshold tradeoffs use Mode A pair scores.

Default exploratory **logit** thresholds are -10, -5, -2, 0, 2, 5, 10; override
with `--thresholds`. For each, report precision, recall, FPR/FNR and confusion
counts separately for EN/RU and overall. Precision is null when no positives are
predicted. These are same-set exploratory thresholds, not held-out validation;
synthetic class balance makes precision nonrepresentative of deployment.

The report chooses one requested recommendation using disclosed conservative
guidance: a common threshold needs precision=1 and recall>=0.9 in both languages
for the gate signal; reranking needs better MRR@3 without a language regression.
Batch-of-3 p95 beyond the configurable `--latency-budget-ms` (default 250 ms)
overrides with “latency too high for live use”. This budget is an experimental
assumption, not a measured product requirement. A synthetic-corpus recommendation
is not permission to integrate a production gate or to tune only for accuracy.

## Outputs

```text
backend/data/relevance_benchmark/results/
  cross_encoder_results.json
  cross_encoder_results.csv
  cross_encoder_report.md
  resolved_manifest.jsonl
```

Generated outputs are ignored by Git. The JSON includes per-pair observations,
before/after candidate order, Top-5 diagnostic, no-answer summaries, threshold
tables, latency, model metadata and provenance. CSV contains all Mode A pair
rows. Markdown presents all modes and the corpus-local recommendation.
