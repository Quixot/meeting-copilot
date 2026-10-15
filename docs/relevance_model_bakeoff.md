# Milestone 13D: frozen multilingual relevance bake-off

This is an isolated CPU measurement tool. It neither imports the production relevance
service nor retrieves E5 candidates, writes database data, or changes production settings.
Real measurements are intentionally manual. No model is selected using public leaderboards.

## Frozen inputs and a policy ceiling

The tool reads the completed 13C report at
`backend/data/relevance_calibration/results/live_relevance_results.json`.
It validates the manifest SHA-256, the twelve ORION source filenames/hashes, all 24 exact
EN/RU query strings, labels, candidate ranks, and five candidates per query. Passage text
is resolved using the same corpus loader as 13C. Previous cross-encoder scores are discarded.
No query translation, cleaning, normalization, new embedding, or retrieval occurs.
Each worker checks the same input identity; the report records both the source report hash
and a query/candidate/corpus identity hash. Keep the source report and corpus unchanged
between runs. A mismatch fails before loading any model.

There are 6 positive and 6 no-answer queries per language, 120 candidate pairs overall.
In the actual frozen 13C data, RU P06's expected ORION-08 is rank 6, outside Top-5.
The maximum possible RU retrieval-aware recall is therefore **5/6 = 83.3%**.
No complete Top-5 retrieval pipeline can meet the >=90% RU end-to-end recall target
on these candidates. This candidate-generation limitation remains visible and is never
counted as a relevance-model false negative.

Two policies are reported separately:

- **Relevance-model policy:** in both languages, candidate-pair precision=1,
  conditional positive-query recall>=0.90 among positives whose expected document
  is in frozen Top-5, and no-answer-query FPR=0. All candidate pairs, including those
  from retrieval-miss queries, still participate in precision. All no-answer queries remain.
- **End-to-end retrieval policy:** keep the same precision and no-answer requirements,
  but measure recall>=0.90 across **all** positive queries. RU P06 remains an end-to-end
  false negative, independent of relevance scores.

Model eligibility, threshold selection, and recommendation use the relevance-model policy
plus CPU latency. A perfect scorer can qualify for production validation while the complete
E5 Top-5 pipeline remains below its end-to-end RU recall target.
Thresholds are derived from
each model's observed raw scores, not reused from production or from another model.
Keep uses `score >= threshold`, so a valid interval is `(lower, upper]`.
Ties are evaluated together. A missing expected document is always an end-to-end false negative.
No-answer query acceptance means any of its five candidates passed.

When no common interval exists, a separately labelled **diagnostic, not policy-qualified**
threshold maximizes the worst-language conditional recall among zero-pair-FP operating points,
then overall conditional recall, then the most conservative threshold. If no useful point exists,
the selected threshold is null. It is never automatically applied to production.
The report never equates model qualification with complete-pipeline qualification.
Each model's `policy_summary` reports `relevance_model_policy_pass`,
`end_to_end_retrieval_policy_pass`, and EN/RU conditional recall, no-answer FPR,
end-to-end recall, positive-query counts, retrieval-miss counts, and maximum achievable recall.
If no diagnostic threshold can be selected, unmeasured recall/FPR values are null, not zero.
`threshold_search.global_feasible` and its intervals refer to relevance-model policy;
`end_to_end_global_feasible` reports whether any threshold satisfies the complete-pipeline policy.

## Adapters and compatibility

Exactly these models are attempted, without substitution:

| Model | CPU input | Maximum tokens | Custom code |
|---|---|---:|---|
| cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | query/passage pair | 512 | no |
| BAAI/bge-reranker-v2-m3 | query/passage pair | 512 | no |
| Alibaba-NLP/gte-multilingual-reranker-base | query/passage pair | 512 | explicit opt-in |
| Horizon-Labs/multilingual-reranker-small | query/passage pair | 384 | no |

The models use Sentence Transformers CrossEncoder, CPU float32, identity activation,
and one raw logit per pair. No sigmoid, softmax, prompt, instruction, or score calibration
is added. Batch size is five for every query. Maximum lengths are explicit; GTE's longer
supported context is unnecessary for these small passages, while Horizon uses its stated
384-token training length. Raw scores are **not comparable across models**.
These direct pair interfaces are documented in the
[BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3),
[GTE model card](https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base), and
[Horizon model card](https://huggingface.co/Horizon-Labs/multilingual-reranker-small).

Only GTE can enable `trust_remote_code`, and only with `--allow-gte-remote-code`.
Review the model's downloaded Python code before granting that option. This authorizes
execution of that model's custom code; it is not needed by the other models.
GTE may reference external `Alibaba-NLP/new-impl` code: a weights snapshot alone might
not populate the Transformers dynamic-module cache required for offline loading.
See the [maintainer's offline-cache discussion](https://huggingface.co/Alibaba-NLP/new-impl/discussions/2).
Missing custom-code dependencies or Transformers/runtime incompatibilities are reported
as incompatible; the tool does not fetch them, patch model configuration, install alternate
dependencies, silently substitute a model, or enable GPU acceleration.
The implementation pass did not verify real weights. Subsequent BGE bake-off and
live validation are recorded in the [13E guide](bge_live_validation.md); this
does not establish compatibility for the other candidates.

## Manual downloads (network access, only when you choose to run them)

Run in WSL2, from `C:\dev\meeting-copilot\backend`'s WSL path:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"

# Baseline: only needed if this local snapshot is not already present.
uv run meeting-copilot-models download \
  --model-id cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 \
  --destination "$HOME/.meeting-copilot/models/mmarco-mMiniLMv2-L12-H384-v1"

uv run meeting-copilot-models download \
  --model-id BAAI/bge-reranker-v2-m3 \
  --destination "$HOME/.meeting-copilot/models/bge-reranker-v2-m3"

uv run meeting-copilot-models download \
  --model-id Alibaba-NLP/gte-multilingual-reranker-base \
  --destination "$HOME/.meeting-copilot/models/gte-multilingual-reranker-base"

uv run meeting-copilot-models download \
  --model-id Horizon-Labs/multilingual-reranker-small \
  --destination "$HOME/.meeting-copilot/models/multilingual-reranker-small"
```

The existing downloader accepts these explicit repository IDs and local destinations;
its generic success message still calls the downloaded snapshot an embedding model.
It downloads snapshots only; it does not test custom code/runtime compatibility.

## Validation and manual bake-off

Model-free validation:

```bash
uv run meeting-copilot-relevance-bakeoff --help
uv run meeting-copilot-relevance-bakeoff --dry-run
```

After manually downloading/reviewing the snapshots, run the actual experiment:

```bash
uv run meeting-copilot-relevance-bakeoff \
  --cache-dir "$HOME/.meeting-copilot/models" \
  --threads 4 \
  --allow-gte-remote-code \
  --output-dir data/relevance_model_bakeoff/results
```

Omit the GTE opt-in to record it as unavailable while testing the other models.
Every model runs serially in a fresh Python process using the same `uv` environment.
Workers force `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, local-only loading,
CPU threads=4 (or the supplied count), inter-op threads=1, and matching OMP/MKL limits.
The parent never imports torch or Sentence Transformers. Per-model timeouts default
to 1800 seconds (`--timeout-seconds`); a timeout/failure is recorded and the next model runs.

Load timing includes lazy ML imports and construction. First Top-5 inference is measured
before warmup; one additional identical batch is warmup, followed by 24 timed warm
Top-5 batches. Warm inference includes tokenization and score conversion, excludes
loading and parent/worker startup, and reports median/p95/max plus raw batch timings.
Filesystem caches are not flushed; fresh processes do not claim cold OS disk caches.
RSS is Linux `/proc/self/status` current resident memory, not peak RSS; load deltas include
Python/ML imports and allocator overhead. Snapshot bytes sum local file sizes and are not
incremental disk usage for shared/symlinked files.

The output directory must be empty to avoid overwriting previous results:

```text
backend/data/relevance_model_bakeoff/results/
  relevance_model_bakeoff.json
  relevance_model_bakeoff.csv
  relevance_model_bakeoff_report.md
```

Generated results are ignored by Git. JSON contains input identity, per-model runtime/
configuration/size, EN/RU distributions and AUC/AP, observed thresholds and intervals,
pair/query confusion counts, retrieval/gate misses, critical cases, latency, and recommendation.
CSV contains every model/query/candidate score, selected-threshold decision, and separate
model/pipeline policy summary, or a failure row. Markdown includes both qualifications,
the model comparison, and a dedicated critical-case table.
All thresholds are same-set exploratory results, not held-out validation.
The mandatory critical cases are RU migrations/uploads/token/health/transcription-no-answer
(the dangerous ORION-05 candidate) and EN token.

The bake-off itself modified no production settings, database state, E5 retrieval,
STT/VAD, Suggestions, or frontend. BGE was subsequently selected for the local
production relevance gate on quality grounds. Frozen RU P06's E5 Top-5 retrieval
ceiling remains a separate candidate-generation issue.
