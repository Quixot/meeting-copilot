# M15B.2 selective history policy

`referential_previous_v2` is an **evaluation-only** fifth query strategy. It changes no meeting or production retrieval path. The implementation was designed from the known M15A development miss: a coordinated Russian follow-up asked how many documents are returned by default without repeating the search topic. The frozen M15B held-out cases were not used to create lexical rules or adjust thresholds.

## Frozen rule

The policy returns `current_only` when there is no previous utterance. Otherwise it first applies the unchanged v1 direct-reference signals (pronouns, demonstratives, and listed deictic phrases); a match returns `direct_reference` and includes the immediately previous utterance. If v1 does not match, v2 checks for a **short coordinated question**:

- English must begin with `And`; Russian must begin with `И` or `А`.
- Quantifier continuations begin with English `how many`, `how much`, or `how long`, or Russian `сколько` or `как долго`, and have at most six words.
- Short location/time fragments begin with English `where` or `when`, or Russian `где`, `когда`, `второй`, or `вторая`, and have at most three words.
- A capitalized token after the first two words blocks this extra rule as a generic signal of an explicit named topic.

A match returns `elliptical_followup` and includes exactly the previous utterance. All other questions use `current_only`. Starting with a conjunction alone is insufficient. The rule has no project vocabulary, document IDs, model calls, or database lookup. The word-count and capitalization tests are deliberately limited grammatical proxies; they can miss an ellipse or include a short self-contained question without an obvious named subject.

Every v2 case records `query_context_reason`. The M15B.1 `query_context_diagnostic` remains separate. A new `query_context_policy_success` metric compares the constructed query with the manifest's expected window: exactly previous-plus-current for coreference, same-topic follow-up, and longer-history categories; current-only for all others. This metric is independent of E5 and BGE outcomes and does not replace final pass/fail. It is a category-level approximation of query-policy correctness, not an annotation of every linguistic nuance.

## Development check before validation

The local development DB was reachable but had zero documents when the fresh five-strategy run was attempted, so its corpus preflight correctly stopped before retrieval. The prior [M15A report](../backend/data/retrieval_query_eval/results/report-m15a.json) has the unchanged development-manifest hash and production E5/BGE configuration. Every v2 query is byte-identical to that report's `current_only` or `current_plus_previous` query for the same case. The explicitly labeled [development replay](../backend/data/retrieval_query_eval/results/report-m15a-v2-development-replay.json) reuses those measured E5/BGE results and latencies; it is not a new model run.

| Development strategy | Pass | Expected-context hit | No-context precision | False-positive context | Stale-topic bleed | Query-policy success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `current_only` | 28/38 | 20/30 | 8/8 | 0/8 | 0/14 | 24/38 |
| `current_plus_previous` | 28/38 | 25/30 | 5/8 | 3/8 | 6/14 | 17/38 |
| `current_rolling` | 28/38 | 26/30 | 5/8 | 3/8 | 9/14 | 13/38 |
| `referential_previous` | 36/38 | 28/30 | 8/8 | 0/8 | 0/14 | 33/38 |
| `referential_previous_v2` | **37/38** | **29/30** | **8/8** | **0/8** | **0/14** | **34/38** |

V2 changes one development query choice from current-only to previous-plus-current: the already-known coordinated follow-up. That case passed in the prior measured previous-plus-current result. Self-contained, topic-switch, stale/no-answer, and direct-reference outcomes stayed as in v1. The one remaining v2 failure on the development set has the expected document at E5 rank 1 but below the BGE threshold.

After the ORION corpus was restored, a fresh [five-strategy development report](../backend/data/retrieval_query_eval/results/report-m15a-v2-development.json) confirmed the replay: all 190 case/strategy query strings, final context lists, pass/fail outcomes, failure labels, reasons, and policy decisions matched. This fresh run occurred before the held-out validation and did not change the frozen rule.

The evaluator source was frozen before the new held-out validation run at SHA-256 `15c9051f12338650d7e4f1a3581006dd4f2061d77018039446836e5f950141c1`, recorded in [policy metadata](../backend/data/retrieval_query_eval/v2_policy.metadata.json). The held-out manifest remains frozen at SHA-256 `55257c7fbabd883235f6e5e0547d3a00d74639d3eb0abbfb0c89ee3d11b3894c`.

## One-time held-out validation

The [validation report](../backend/data/retrieval_query_eval/results/report-m15b-v2-validation.json) contains all 160 case/strategy rows and the same held-out manifest hash. It used the local E5 and BGE snapshots, K=5, threshold −1.8, max context=3, no repair, and a read-only repeatable-read transaction.

| Strategy | Pass | Expected-context hit | Final Top-1 | E5 Top-1 | No-context precision | False-positive context | Stale-topic bleed | Query-policy success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `current_only` | 23/32 | 17/24 | 17/24 | 17/24 | 7/8 | 1/8 | 1/18 | 20/32 |
| `current_plus_previous` | 18/32 | 17/24 | 16/24 | 18/24 | 5/8 | 3/8 | 10/18 | 12/32 |
| `current_rolling` | 16/32 | 17/24 | 14/24 | 15/24 | 5/8 | 3/8 | 13/18 | 10/32 |
| `referential_previous` | 27/32 | 20/24 | 20/24 | 22/24 | 8/8 | 0/8 | 1/18 | 26/32 |
| `referential_previous_v2` | **28/32** | **21/24** | **21/24** | 22/24 | **8/8** | **0/8** | 1/18 | 26/32 |

| Category | Current only | Plus previous | Rolling | Referential v1 | Referential v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Self-contained | 6/6 | 0/6 | 0/6 | 6/6 | 6/6 |
| Coreference required | 2/6 | 4/6 | 4/6 | 4/6 | 4/6 |
| Same-topic follow-up | 1/4 | 4/4 | 4/4 | 2/4 | **3/4** |
| Topic switch | 5/6 | 3/6 | 1/6 | 5/6 | 5/6 |
| Stale/no-answer | 4/4 | 1/4 | 1/4 | 4/4 | 4/4 |
| Ambiguous | 3/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| Longer history | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |

V2's only extra end-to-end pass came from a coordinated follow-up whose previous utterance supplied the subject: the expected document moved from E5 rank 3 with a rejected BGE score to rank 1 with an accepted score. Coreference stayed at 4/6. The no-context, self-contained, stale/no-answer, and ambiguous guardrails stayed at their v1 values.

The **query-policy score did not improve**. V2 correctly added history for one required follow-up, but it also added history to a self-contained topic switch. In that topic switch, the current-only query already retrieved the expected retention document. Adding the prior storage turn moved the expected document from E5 rank 1 to rank 3 and introduced the stale storage document as an E5 candidate. BGE rejected that stale candidate, so final topic-switch success and final stale-topic bleed stayed at v1 levels. The strict *no new query-history bleed on topic switches* guardrail therefore **regressed at query construction**, despite the unchanged final-context result. The frozen rule was not adjusted after this observation.

The four remaining v2 end-to-end failures are:

- `h09`: direct-reference policy was correct; authentication was E5 rank 1, rejected by BGE at −3.7317. Relevance false negative.
- `h10`: direct-reference policy was correct; background jobs was E5 rank 1, rejected by BGE at −5.7846. Relevance false negative.
- `h16`: v2 kept current-only for a dependent follow-up. Storage was E5 rank 3, rejected by BGE at −3.1813; previous-plus-current had storage at rank 1 and accepted at +0.9075. Query-policy miss with a downstream relevance false negative (`query_context_diagnostic=insufficient_context`).
- `h20`: v2 used current-only correctly and accepted the expected backend/API document, but BGE also accepted the stale background-jobs document at −0.4069. The same false positive occurs with `current_only`; this is stale-topic bleed at the relevance gate, not inherited query history.

No v2 end-to-end failure was an E5 retrieval miss or an ambiguous false positive. Average/p95 total retrieval latency in milliseconds was 1039.0/1311.0 (`current_only`), 1263.8/1389.2 (`current_plus_previous`), 1276.1/1500.7 (`current_rolling`), 1178.5/1352.8 (v1), and 1191.9/1333.8 (v2). The report also separates E5 and BGE latency. V2 remains evaluation-only; these results are not a production promotion decision.
