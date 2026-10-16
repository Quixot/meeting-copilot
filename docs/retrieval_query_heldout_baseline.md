# M15B.1 frozen held-out query-strategy baseline

The [held-out manifest](../backend/data/retrieval_query_eval/heldout_manifest.jsonl) was hand-labeled and frozen **before** the real retrieval run. Its SHA-256 is `55257c7fbabd883235f6e5e0547d3a00d74639d3eb0abbfb0c89ee3d11b3894c`. The [freeze metadata](../backend/data/retrieval_query_eval/heldout_manifest.metadata.json) records 32 cases, balanced 16 English / 16 Russian. The manifest was not edited after the baseline. Any annotation concern discovered later should be recorded and addressed in a new dataset version.

The local [baseline JSON report](../backend/data/retrieval_query_eval/results/report-m15b-heldout-baseline.json) records all 128 case/strategy evaluations, the manifest hash, exact queries, E5 candidate similarity, BGE score and acceptance, final document names, failure labels, and latency. It contains no KB document bodies. The report is intentionally ignored by Git because it is a generated local measurement.

## Overall result

| Existing strategy | Pass | Expected final-context hit | Final Top-1 | E5 Top-1 | No-context precision | False-positive context | Stale-topic bleed | Coreference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `current_only` | 23/32 | 17/24 | 17/24 | 17/24 | 7/8 | 1/8 | 1/18 | 2/6 |
| `current_plus_previous` | 18/32 | 17/24 | 16/24 | 18/24 | 5/8 | 3/8 | 10/18 | 4/6 |
| `current_rolling` | 16/32 | 17/24 | 14/24 | 15/24 | 5/8 | 3/8 | 13/18 | 4/6 |
| `referential_previous` | 27/32 | 20/24 | 20/24 | 22/24 | 8/8 | 0/8 | 1/18 | 4/6 |

The stale-topic denominator is 18 cases with a labeled stale document. It counts any accepted stale document, even when an expected document is also accepted. In particular, this observation alone does not prove the stale document came from inherited history.

## Category pass counts

| Category | Cases | Current only | Plus previous | Rolling | Referential previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| Self-contained | 6 | 6 | 0 | 0 | 6 |
| Coreference required | 6 | 2 | 4 | 4 | 4 |
| Same-topic follow-up | 4 | 1 | 4 | 4 | 2 |
| Topic switch | 6 | 5 | 3 | 1 | 5 |
| Stale context / no answer | 4 | 4 | 1 | 1 | 4 |
| Ambiguous without context | 4 | 3 | 4 | 4 | 4 |
| Longer history, recent topic | 2 | 2 | 2 | 2 | 2 |

## `referential_previous` failures

| Case | Observation | Attribution |
| --- | --- | --- |
| `h09` | Access-token document was E5 rank 1, but BGE scored it −3.7317 below −1.8. | BGE relevance false negative. The query included the prior utterance. |
| `h10` | Background-jobs document was E5 rank 1, but BGE scored it −5.7846. | BGE relevance false negative. The query included the prior utterance. |
| `h15` | Russian “И сколько действует второй?” omitted the prior access/refresh-token utterance. The current-only query had the authentication document at E5 rank 3, rejected at −7.8736; with previous context it was rank 1 and accepted at +1.9033. | Referential heuristic missed required context; the case retains `relevance_false_negative` and adds `query_context_diagnostic=insufficient_context`. |
| `h16` | Russian “А как называется bucket?” omitted the prior storage utterance. The current-only query had the storage document at E5 rank 3, rejected at −3.1813; with previous context it was rank 1 and accepted at +0.9075. | Referential heuristic missed required context; the case retains `relevance_false_negative` and adds `query_context_diagnostic=insufficient_context`. |
| `h20` | Backend/API was accepted at rank 1, but the old background-jobs document was also accepted at −0.4069. The same stale document was accepted with `current_only`, which had no inherited history. | Stale-topic bleed in final context; this instance is also a relevance-gate false positive. Rolling and plus-previous made the stale document dominate. |

The failure taxonomy and pass/fail rules are unchanged. The evaluation-only `query_context_diagnostic` identifies a missing prior utterance without disguising an E5 candidate rejected by BGE. The result supports selective history over the current rolling query on this fixed set, while leaving both relevance errors and heuristic misses visible. It is a baseline for later work, not a production strategy change.

The run used the local `intfloat/multilingual-e5-small` E5 model, `BAAI/bge-reranker-v2-m3`, K=5, threshold −1.8, max context=3, and no semantic repair. The local development KB was queried in a `REPEATABLE READ, READ ONLY` transaction. No documents were inserted, deleted, or re-embedded.
