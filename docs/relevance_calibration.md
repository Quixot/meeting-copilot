# Milestone 13C: live-style relevance calibration

This was a separate offline experiment, not a threshold/configuration change.
It never queries PostgreSQL, starts a meeting, or changes any production vectors,
retrieval settings, STT/VAD, Suggestions, or UI. At the time of 13C, the baseline
threshold was 0.0 with Top-5 and maximum 3. The later 13E local BGE gate uses a
provisional `-1.8` threshold; see [live validation](bge_live_validation.md).

## Dataset and execution

The tracked manifest `backend/data/relevance_calibration/manifest.jsonl` contains
24 exact independent utterances: six positive and six no-answer semantic cases
in both Russian and English. P01 RU exactly preserves the observed live sentence
(including the missing comma). No transcript cleanup, history, translation or
query rewriting is applied.

All 12 ORION texts use the existing production-sized chunk normalization. The
benchmark reuses the in-memory E5 adapter with the production profile's `query: `
and `passage: ` prefixes and normalized cosine similarity. It ranks all 12 to
locate the expected document, but sends **only Top-5** to the CPU cross-encoder
in a single prediction call. No outside-candidate scoring is used to hide misses.
The scorer is reused from 13A with explicit empty prompt, identity activation
and no softmax, matching the production adapter's raw query/text formatting.

Each output retains exact utterance, language, expectation, all five E5 ranks,
filenames, cosine similarities and raw relevance logits. Expected document scores
are null when absent from Top-5, rather than fabricated or scored out-of-band.
The highest-scoring candidate and its relation to the expected document are
explicit; this does not reorder E5 results or change production behavior.

## Manual real benchmark (WSL2 only)

Use the existing cached models and saved clean-query result. No real model run
is performed automatically. The command does not source `.env.local`:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
HF_HUB_OFFLINE=1 uv run meeting-copilot-relevance-calibration \
  --manifest data/relevance_calibration/manifest.jsonl \
  --corpus-dir ../docs/orion_retrieval_kb_12_files \
  --clean-results data/relevance_benchmark/results/cross_encoder_results.json \
  --e5-model-path "$HOME/.meeting-copilot/models/multilingual-e5-small" \
  --model-path "$HOME/.meeting-copilot/models/mmarco-mMiniLMv2-L12-H384-v1" \
  --output-dir data/relevance_calibration/results
```

For model-free validation:

```bash
uv run meeting-copilot-relevance-calibration --help
uv run meeting-copilot-relevance-calibration --dry-run
```

Dry-run verifies manifest/corpus and clean-result provenance but does not import
torch or Sentence Transformers. A fresh clone needs the ignored saved 13A result
to compare with; tests use synthetic clean results instead. Local model paths
load strictly offline. Without a path only cache lookup is allowed, unless the
operator explicitly passes `--allow-download` (not needed with complete snapshots).
The calibration never writes production environment variables.

Outputs (ignored by Git, existing measurements never overwritten):

```text
backend/data/relevance_calibration/results/
  live_relevance_results.json
  live_relevance_results.csv
  live_relevance_report.md
```

CSV has one row per candidate (normally 120); JSON/Markdown also include per-query
summaries, clean comparisons, recommendations and latency. Choose a new output
directory for reruns. Source hashes, model IDs, runtime versions and encoding
policies are recorded. Previous benchmark reports remain untouched.

## Threshold analysis and shift interpretation

The exploratory threshold list is -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25,
0.5, 1.0. They are **logits, not probabilities**, and are report-only. Two explicitly
different confusion-matrix views prevent optimistic treatment of retrieval misses:

- Candidate pairs: each retrieved pair is labeled by the known expected filename;
  other candidates are hard negatives, and all no-answer candidates are negative.
  Precision/recall/FPR/FNR count only observed pairs (conditional on retrieval).
- Retrieval-aware query decisions: positives pass only when their expected chunk
  is present and above threshold; missing expected documents are always false
  negatives. No-answer queries are false positives if **any** Top-5 candidate passes.
  Pair precision still detects irrelevant extras alongside correct positives.

Report both views overall and by language, with raw TP/FP/TN/FN. The conservative
same-set guidance requires one common threshold with pair precision=1, positive-query
recall>=0.9 and no-answer-query FPR=0 in each language. Six positives per language
mean a single miss is already below 0.9: this small-sample granularity is not proof
that the model is unsuitable. Never choose a production threshold solely by accuracy.

Clean and live data are never pooled. Reports keep full clean score distributions
and threshold-zero metrics separately, signed mean shifts, and matched-topic
expected-score deltas using the clean query for the same document/language.
Both migration paraphrases reference the same clean migration query. The clean
dataset has 12 positive topics/language versus six live paraphrases, and negatives
were selected from Top-3 rather than Top-5. Sampling differences can contribute to
observed shifts; matched-topic positives provide the more controlled comparison.

## External observation: not an inferred label

The report carries the exact external operation: five candidates, zero accepted,
threshold 0.0, min -8.3793, max -0.1922. Its max-score document remains **unknown**.
The isolated P01 RU result identifies its own winning candidate and expected score,
then compares min/max with the live log. It never assigns the observed -0.1922 to
the migration document by assumption.

Default material-difference tolerance is 0.1 raw-logit units (a disclosed diagnostic
heuristic; override with `--live-score-tolerance`). A larger min/max difference
flags follow-up of the exact production query, candidate text/corpus,
model snapshot, and runtime before threshold tuning. It suggests input mismatch;
it does **not** prove a query-construction bug. At the time of this calibration,
production's rolling query could contain more than the latest recognized sentence;
the harness deliberately did not. M15C subsequently replaced the default query
with the conservative `referential_previous` v1 policy.

## Cold versus warm latency

The real run measures model construction/import load time, the first actual Top-5
prediction, a separate repeat Top-5 warmup, then 24 warm Top-5 batches with median,
p95 and max. No synthetic single-pair warmup precedes the first measured batch.
It records first-prediction/warm-median and (load+first)/warm-median ratios so the
external ~1746 ms first operation is not confused with predict-only time.
Production's queueing and lazy imports differ from isolated timing; neither the
external figure nor the prior ~60 ms Top-3 p95 is treated as a newly measured result.
For an explicit descriptive flag, “substantially slower” means at least twice the
warm median; this timing heuristic has no effect on production configuration.

The recommendation answers the current-policy, lower-threshold, separation,
global EN/RU threshold and input-mismatch questions without updating configuration.
Real-KB/held-out validation remains required before any follow-up threshold change.
