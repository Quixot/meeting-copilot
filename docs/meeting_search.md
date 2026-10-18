# M19A Meeting Search Baseline

Meeting History now has PostgreSQL lexical search over persisted meetings. This milestone adds **no meeting embeddings, pgvector meeting index, semantic search, or KB search coupling**.

## Index and refresh

Migration `0004_meeting_search` adds `meetings.search_vector` and a GIN index. The vector stores derived lexemes, not a second copy of transcript or artifact text. The migration backfills all existing meetings. `meeting_search_document(id)` combines only these persisted fields:

| Weight | Fields |
| --- | --- |
| A | Artifact decisions, action text, action owner, action due, unresolved questions |
| B | Artifact summary |
| C | Quality-accepted raw transcript utterances, in sequence order |

PostgreSQL `jsonb_to_tsvector` extracts only string values from the artifact arrays. The repository refreshes the vector in the same transaction that saves a new meeting and ordered utterances, and again when a successful artifact is stored. A failed artifact still leaves the transcript indexed. Retrieval-repair text, KB chunks, Suggestions, Relevant Context, and provider prompts are excluded. Application-memory scanning is not used for production search.

`simple` is used for English and Russian to avoid English stemming on Russian text. It lowercases and tokenizes both scripts, but does not stem either language or understand synonyms. The API removes a small fixed set of common question words, then passes ordinary tokens to `plainto_tsquery('simple', ...)`. Remaining terms are combined with AND. Punctuation-heavy input is safe; blank input is rejected and a query with no searchable tokens returns no results. The term filter can remove a useful word in some contexts, and strict AND matching can miss otherwise relevant meetings.

`GET /api/meetings/search?q=...&limit=20&offset=0` returns meeting metadata and an optional summary preview, never complete transcripts. Limits are 1–100; offsets are 0–10,000. Results use PostgreSQL `ts_rank_cd` descending, then meeting end time and ID descending for stable ties. Raw rank is not exposed as confidence. The existing detail endpoint opens a result. In the desktop, blank search shows recent meetings; typing searches, clearing returns to recent history, and Refresh reruns the current request. An older response cannot overwrite a newer query. A failed fetch leaves the currently displayed rows in place.

## Frozen baseline evaluation

The evaluation-only [corpus](../backend/src/meeting_copilot_backend/meeting_search_eval_data.py) has 24 synthetic EN/RU meetings and 38 fixed queries. It is independent of production meetings and KB documents. Query labels cover exact terms, multi-term searches, decisions, actions/owner/due, unresolved questions, transcript-only terms, morphology, paraphrases, and expected no-result cases. It deliberately includes lexical misses. The CLI requires `KB_TEST_DATABASE_URL` to name an explicit PostgreSQL database ending in `_test`, requires that database to be otherwise empty, loads the corpus, writes a JSON report, and removes its evaluation rows afterward.

Run from repository root in WSL2 after applying migrations to the isolated test DB:

```bash
KB_TEST_DATABASE_URL='postgresql+asyncpg://meeting_copilot:meeting_copilot@127.0.0.1:5432/meeting_copilot_test' \
UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend" \
uv run --project backend meeting-copilot-meeting-search-eval \
  --output backend/reports/m19a_meeting_search_baseline.json
```

The [saved report](../backend/reports/m19a_meeting_search_baseline.json) is the observed M19A baseline, not blind validation. Hit@1, Hit@3, and MRR are calculated over answerable queries; no-result precision is the fraction of expected no-result queries that return no meetings. Metrics are also broken down by language and query type. Query latency is measured around each repository search separately.

| Metric | Overall | EN | RU |
| --- | ---: | ---: | ---: |
| Answerable queries | 34 | 21 | 13 |
| Hit@1 | 0.824 | 0.810 | 0.846 |
| Hit@3 | 0.824 | 0.810 | 0.846 |
| MRR | 0.824 | 0.810 | 0.846 |
| No-result precision | 1.000 | 1.000 | 1.000 |

Observed misses: five lexical/paraphrase mismatches and one Russian morphology/tokenization mismatch. The multi-term “bucket upload retry” case also misses because the words appear in different forms or documents. This set produced no ranking errors or false positives; that does not establish that those failure modes are absent in real meetings. Mean local query latency was about 22.9 ms, with p95 about 26.7 ms. These times include local DB round trips and are environment-specific.

Before selecting semantic or hybrid behavior in M19B, create a new held-out corpus and queries. Do not reuse this observed set as blind validation or tune production ranking repeatedly against it.

## M19B frozen validation protocol

The M19A figures above are an observed development baseline. M19B freezes a distinct set of 32 synthetic meetings and 54 labeled queries (16/16 EN/RU meetings; 27/27 EN/RU queries) in `meeting_search_m19b_data.py`. The manifest records the canonical dataset SHA-256 `567d55e0ee8e2c1a65ac3fcb8f53832505f548f0581ecd447b45ad4f6297eca5` and a source-file hash. Queries cover exact terms, paraphrases, morphology, cross-language wording, multi-term requests, transcript and artifact facts, decisions, actions, owner/due, unresolved questions, overlapping topics, and no-answer cases. No M19A utterance or query string is reused exactly. The manifest was written before any held-out retrieval run. Any subsequent correction requires a new dataset version and a separately reported result.

The representation and ranking policy were fixed before the held-out replay. On the **observed M19A development set only**, artifact-only E5 represented 24 meetings with 24 vectors and reached Hit@1 32/34 and Hit@3 33/34. Chunked E5 represented those same meetings with 114 vectors and reached Hit@1 33/34 and Hit@3 34/34. M19B selected **chunked** because it includes accepted transcript facts and improved both development measures. This is a development choice, not held-out evidence.

Chunk boundaries are deterministic: one artifact chunk per summary, decision, action (including owner and due), and unresolved question line, split at 400 characters. Each quality-accepted persisted raw utterance becomes its own transcript chunk, split into 400-character windows; at most the first 32 persisted utterances are represented. The artifact-only comparison concatenates artifact lines and caps them at 800 characters. Every chunk has a meeting key; the best cosine-scoring chunk represents that meeting, and ties sort by chunk ID then meeting key. This is an evaluation-only in-process vector corpus, separate from KB vectors. Retrieval-repair text, Suggestions, Relevant Context, and KB content never enter it.

The fixed semantic policy uses local `intfloat/multilingual-e5-small`, `query: ` and `passage: ` prefixes, normalized vectors, and cosine ranking. Query embeddings are computed once per query. The fixed hybrid policy is unweighted meeting-level reciprocal rank fusion with `k=60` over the unchanged PostgreSQL lexical order and semantic order. No BGE or LLM reranker is used. Neither semantic nor hybrid has a no-answer threshold; their no-answer false positives are measured openly. No held-out similarity cutoff is selected.

### Frozen held-out result

The [local generated report](../backend/reports/m19b_meeting_search_validation.json) contains each query's expected meeting, Top-10 ranking, best matching semantic chunk and cosine similarity, fused source ranks, latency components, and failure label. The report is ignored by Git. The lexical replay calls the unchanged production repository method against an otherwise empty, migrated `meeting_copilot_test` database. The semantic corpus has 188 in-process vectors, averaging 5.875 chunks per meeting. Index embedding, including first model load, took 6.0 seconds; it is excluded from per-query latency.

| Strategy | Hit@1 | Hit@3 | MRR | EN Hit@1 | RU Hit@1 | No-result precision | Mean / p95 query ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PostgreSQL lexical | 0.354 | 0.354 | 0.354 | 0.333 | 0.375 | 1.000 | 21.0 / 22.4 |
| E5 chunked semantic | 0.833 | 0.875 | 0.862 | 0.875 | 0.792 | 0.000 | 13.3 / 16.2 |
| RRF hybrid | 0.833 | 0.875 | 0.862 | 0.875 | 0.792 | 0.000 | 34.3 / 37.5 |

Hit@1, Hit@3, and MRR use the 48 answerable queries; no-result precision uses the six no-answer queries. Mean component times were lexical DB 21.0 ms, semantic query embedding 10.8 ms and in-process ranking 2.5 ms, and hybrid fusion 0.013 ms in addition to both searches. EN MRR was 0.333 / 0.908 / 0.908 and RU MRR was 0.375 / 0.816 / 0.816 for lexical / semantic / hybrid, respectively. These are local development timings, not production latency measurements.

| Query category | N | Lexical Hit@1 | Semantic Hit@1 | Hybrid Hit@1 |
| --- | ---: | ---: | ---: | ---: |
| Exact lexical | 6 | 0.833 | 1.000 | 1.000 |
| Paraphrase | 5 | 0.000 | 1.000 | 1.000 |
| Morphology | 4 | 0.000 | 0.750 | 0.750 |
| Cross-language wording | 5 | 0.000 | 0.400 | 0.400 |
| Multi-term | 4 | 1.000 | 1.000 | 1.000 |
| Transcript-only fact | 4 | 0.000 | 1.000 | 1.000 |
| Artifact-summary fact | 2 | 1.000 | 1.000 | 1.000 |
| Decision | 4 | 0.000 | 1.000 | 1.000 |
| Action item | 4 | 0.000 | 0.750 | 0.750 |
| Owner / due | 4 | 1.000 | 1.000 | 1.000 |
| Unresolved question | 2 | 1.000 | 1.000 | 1.000 |
| Ambiguous overlapping topic | 4 | 0.000 | 0.250 | 0.250 |
| No-answer | 6 | n/a | n/a | n/a |

The lexical baseline correctly returned nothing for all six no-answer requests and found five of six exact-identifier cases, all four multi-term cases, both summary cases, all owner/due cases, and both unresolved-question cases. Its low overall score reflects `plainto_tsquery` AND semantics on this more conversational held-out set; it is not directly comparable to the easier observed M19A development number. E5 recovered all five paraphrases, three of four morphology cases, all four transcript-only cases, and all four decisions. Its best chunks show that transcript windows supplied the evidence for V25–V28. Cross-language (2/5) and overlapping-topic (1/4) queries remained difficult: V12 preferred another Compose meeting, V19/V20 confused related queues and notifications, and V45/V47/V48 ranked similar but wrong discussions above the target. V38 missed the assigned email-delay action. These are evidence-based ranking and similar-meeting errors, not missing annotations.

RRF brought no Top-3 improvement over semantic retrieval on any query in this set and retained all six semantic no-answer false positives. Its extra database work raised mean latency to 34.3 ms. The semantic cosine values in the report are diagnostic only; no held-out cutoff was chosen or exposed as confidence. A separate development/calibration set would be required to choose and then validate an abstention rule.

**Decision: MIXED.** Answerable ranking improved materially, including paraphrases and Russian morphology, but no-answer safety regressed from 6/6 to 0/6. Keep the production PostgreSQL lexical search and Meeting History UI unchanged. Do not productionize M19C semantic or hybrid search from this result alone. A future candidate needs a separately calibrated and then held-out validated no-answer policy and better disambiguation of overlapping meetings. The synthetic corpus and shared project vocabulary also limit generalization to real meeting history.

The M19B run inserted 32 `m19b-eval-` meeting rows with their utterances and artifacts into the explicit `_test` database and deleted them in `finally`; a post-run count found zero meeting rows. It created no schema or production meeting vectors and did not mutate the normal development database or KB data.

## M19B.1 abstention calibration and blind validation

M19B's answerable semantic ranking was strong, but it returned results for all six no-answer queries. Those M19B scores were already observed and were **not used** to choose M19B.1 parameters. Production search remains lexical.

### Development selection before the blind run

Development calibration used the observed M19A corpus (24 meetings, 34 answerable and four no-answer queries) plus 16 newly labeled topical hard negatives: 54 queries in total, with 20 no-answer cases. The [local development report](../backend/reports/m19b1_development_calibration.json) records per-query scores and a fixed-grid bake-off. Top-1 cosine distributions were:

| Development distribution | Answerable, n=34 | No-answer, n=20 |
| --- | ---: | ---: |
| Minimum | 0.814 | 0.792 |
| Median | 0.881 | 0.826 |
| 90th percentile | 0.903 | 0.858 |
| Maximum | 0.937 | 0.862 |
| Top-1 minus Top-2 median | 0.0346 | 0.0141 |
| Margin range | 0.00036–0.0847 | 0.00007–0.0719 |

Candidate A accepted the top meeting when its best chunk cosine was at least a fixed threshold. Candidate B required **both** that threshold and a minimum Top-1/Top-2 meeting margin. At threshold 0.84, A abstained on 50% of no-answer queries and falsely abstained on 9% of answerable queries. At 0.86, A abstained on 90% of no-answer queries but falsely abstained on 26% of answerable queries. Adding a 0.01 margin at 0.86 kept no-answer abstention at 90% and increased false abstention to 38%; larger margins were worse. A 0.88 threshold abstained on all no-answer queries but falsely abstained on 47% of answerable queries. The development data already showed serious EN/RU asymmetry at 0.86: EN false abstention 43%, RU 0%. The safety-first selection was therefore a cautious test candidate, not a production recommendation. The optional BGE cross-encoder was not evaluated: it would add a second model and threshold, while the simple-gate tradeoff was already poor and prior KB evaluation had multilingual false negatives.

The selected policy was frozen **before creating the new blind corpus**: `top1 best-chunk cosine >= 0.86`, no margin, Top-10 chunk-to-meeting collapse unchanged. [Policy metadata](../backend/src/meeting_copilot_backend/meeting_search_abstention_policy.json) has SHA-256 `d053c02e48c07be7572493b786f409a1e861bfa8c1f731728fd213e90043f0c0`. The gate either returns the original semantic meeting ranking or abstains; it never reorders meetings. A single candidate needs only the absolute threshold. Cosine similarity is a ranking signal, **not a confidence probability**, and is not exposed to users.

### New frozen blind set and result

The [new blind fixture](../backend/src/meeting_copilot_backend/meeting_search_m19b1_data.py) contains 30 synthetic meetings (15 EN, 15 RU) and 54 queries (27 EN, 27 RU): 34 answerable and 20 no-answer, including 16 hard negatives that ask for unsupported facts about discussed topics. It has no exact utterance or query overlap with M19A or M19B. The [freeze manifest](../backend/src/meeting_copilot_backend/meeting_search_m19b1_manifest.json) records dataset SHA-256 `eba634274bfa0f1870678451312e9122c41328400549b0551b961d8a04b6f9b1` and the already frozen policy SHA. The dataset was validated and frozen before the single lexical, ungated E5, and gated E5 run. No parameters were changed after the run. The [local blind report](../backend/reports/m19b1_abstention_validation.json) includes every ranking, best chunk, gate decision, failure label, and latency component. A post-run diagnostic-only correction changed lexical failure labels from semantic terms to lexical terms; rankings, gate decisions, and metrics were untouched.

| Blind metric | Lexical | Ungated E5 | Frozen gated E5 |
| --- | ---: | ---: | ---: |
| Answerable Hit@1 | 0.294 | 0.882 | 0.441 |
| Answerable Hit@3 | 0.294 | 0.971 | 0.441 |
| Answerable MRR | 0.294 | 0.926 | 0.441 |
| Answerable accepted-result rate | 0.294 | 1.000 | 0.441 |
| Answerable false-abstention rate | n/a (lexical miss rate 0.706) | 0.000 | 0.559 |
| No-answer abstention | 1.000 | 0.000 | 0.900 |
| No-answer false-positive rate | 0.000 | 1.000 | 0.100 |
| Mean query latency | 22.1 ms | 12.1 ms | 12.1 ms |

EN/RU Hit@1 was 0.294/0.294 for lexical, 0.882/0.882 for ungated E5, and 0.412/0.471 for gated E5. Gated false abstention was 0.588 EN and 0.529 RU; no-answer abstention was 0.900 in both languages. Mean E5 components were 10.1 ms query embedding and 2.0 ms in-process ranking; the gate added 0.005 ms. The 141-vector corpus averaged 4.7 chunks per meeting; index embedding including first model load took 8.9 seconds and is excluded from query latency. These are local development timings.

| Answerable category | N | Lexical Hit@1 | Ungated Hit@1 | Gated Hit@1 | Gated false abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact lexical | 4 | 1.00 | 1.00 | 0.75 | 0.25 |
| Paraphrase | 4 | 0.00 | 0.50 | 0.00 | 1.00 |
| Morphology | 2 | 0.00 | 1.00 | 0.00 | 1.00 |
| Cross-language | 2 | 0.00 | 0.00 | 0.00 | 1.00 |
| Transcript-only | 4 | 0.00 | 1.00 | 0.50 | 0.50 |
| Artifact summary | 2 | 1.00 | 1.00 | 1.00 | 0.00 |
| Decision | 4 | 0.00 | 1.00 | 0.00 | 1.00 |
| Action item | 4 | 0.00 | 1.00 | 0.25 | 0.75 |
| Owner / due | 2 | 1.00 | 1.00 | 1.00 | 0.00 |
| Unresolved question | 2 | 1.00 | 1.00 | 1.00 | 0.00 |
| Overlapping topic | 4 | 0.00 | 1.00 | 0.75 | 0.25 |

The gate falsely abstained on **19 answerable queries**: T01 (exact); T05–T08 (paraphrase, including T06/T07 where ungated rank was 2); T09–T10 (morphology); T11–T12 (cross-language, with T12 absent from Top-10); T13 and T16 (transcript-only); T19–T22 (all decisions); T24–T26 (actions); and T31 (overlapping topic). Eighteen of these had the correct meeting at semantic Top-1 or Top-2. This is a relevance-gate false-negative problem on top of the separate T06/T07/T11/T12 ranking misses.

Two hard negatives passed the gate. **T38** asked where MinIO archives were made public; the top B04 chunk merely said the archive contains documents from several departments, without approving public access. **T49** asked when flags became enabled automatically; B17's top chunk says flags *currently* activate automatically after deployment. This label is questionable because the transcript does support automatic activation, though it gives no date and the decision later requires manual approval. It is recorded as a possible **annotation issue**. The frozen label, report, and 18/20 official abstention figure remain unchanged; there was no edit or rerun. All four unrelated no-answer cases abstained; the topical hard negatives were 14/16.

**Decision: NO-GO for this simple semantic gate.** It meets the nominal 0.90 abstention target but loses too much answerable retrieval: Hit@1 falls below the 0.80 criterion, with 55.9% false abstention and severe category failures. Keep production PostgreSQL lexical search and desktop behavior unchanged. Neither the frozen threshold nor BGE should be promoted from this evidence. A future design needs separate development and blind validation with fact-level support for hard negatives; the current cosine threshold cannot reliably distinguish topical similarity from a supported decision or action.

M19B.1 created no schema and no production meeting vectors. Its one blind run inserted 30 `m19b1-eval-` meetings with utterances and artifacts into the explicit `meeting_copilot_test` database, then deleted the prefixed rows and cascades in `finally`. It did not mutate normal development or KB data.

## M19B.2 cross-encoder meeting relevance development evaluation

M19B established strong ungated E5 answerable ranking (Hit@1 0.833, Hit@3 0.875), but no no-answer abstention. M19B.1's frozen cosine gate abstained on 0.900 of no-answer queries while falsely abstaining on 0.559 of answerable queries. The overlap between observed answerable and no-answer cosine scores above explains that NO-GO. M19B.2 tested whether the **existing local** `BAAI/bge-reranker-v2-m3` cross-encoder separates a query from its candidate meeting passage more usefully. This is development analysis only; production search remains PostgreSQL FTS.

The [evaluation code](../backend/src/meeting_copilot_backend/meeting_search_bge_eval.py) reuses the M19B chunked E5 representation and ranking on the now-observed M19A, M19B, and M19B.1 datasets. Input to BGE is exactly `(query, candidate chunk text)`: persisted artifact text or accepted raw transcript text. It never uses a generated explanation, repaired transcript, combined unrelated chunks, or KB content. The existing scorer loads the local CPU model with `local_files_only=True`, returns **raw logits**, and applies no score normalization. Strategy A gates E5's Top1 meeting using its best chunk; Strategy B scores one best chunk from each of the Top3 unique meetings in **one batch** and picks the highest accepted score. Ties use E5 rank then meeting key. Both accept scores `>= threshold`. BGE scores are neither probabilities nor user-facing confidence. E5 cosine is likewise a ranking signal, not confidence.

The [local pair scores](../backend/reports/m19b2_development_pairs.json) contain 146 observed queries and 438 E5-selected candidate pairs. T49 is explicitly marked disputed because its historic no-answer annotation is ambiguous. It is excluded from decisive calibration, leaving **145 queries: 116 answerable and 29 no-answer**. The historical M19B.1 fixture, label, report, and frozen metrics were not changed. E5 alone placed a relevant meeting first for 103/116 answerable queries and within Top3 for 109/116. The separate [supporting-passage audit](../backend/src/meeting_copilot_backend/meeting_search_bge_dev_pairs.py) identifies 34 supporting passages from M19B.1 answerable cases, balanced 17 EN/17 RU. Pair calibration compares them with 126 E5-selected wrong-meeting or no-answer candidate passages, including 57 candidates from no-answer queries. These are hard semantic negatives, not random passages. A relevant *meeting* label on an E5 candidate does not by itself assert its particular chunk supports the query; the curated supporting-passage set supplies the positive pair labels.

| Raw BGE logit distribution | Supporting passages, n=34 | Hard candidate negatives, n=126 |
| --- | ---: | ---: |
| Minimum | -10.77 | -11.04 |
| Median | -0.14 | -10.46 |
| 90th percentile | 5.77 | -5.07 |
| Maximum | 10.68 | -2.23 |

EN supporting and negative medians were -0.14 and -10.36; RU medians were 0.98 and -10.49. There is useful separation for many pairs, but the low-scoring tail of genuinely supporting passages overlaps the negatives. At threshold -2.75, audited pair precision was 0.857, recall 0.706, false-positive rate 0.032, and false-negative rate 0.294. At -2.5 they were 0.923, 0.706, 0.016, and 0.294. The [analysis report](../backend/reports/m19b2_development_analysis.json) contains the complete fixed threshold grid, per-language and per-category metrics, pair distributions, and query decisions.

| Observed development query metric | Ungated E5 | A, threshold -2.75 | B, threshold -2.5 | B, KB reference -1.8 |
| --- | ---: | ---: | ---: | ---: |
| Answerable Hit@1 | 0.888 | 0.716 | 0.698 | 0.672 |
| Answerable false-abstention | 0.000 | 0.276 | 0.267 | 0.302 |
| No-answer abstention | 0.000 | 0.931 | 0.931 | 1.000 |
| No-answer false-positive rate | 1.000 | 0.069 | 0.069 | 0.000 |

The displayed A/B thresholds are **development comparison points, not frozen policies**. Across the tested grid, no A or B setting met both the 0.90 no-answer abstention and 0.15 answerable false-abstention targets. At the displayed safety points, EN/RU false abstention was 0.290/0.259 for A and 0.258/0.278 for B; there was no large aggregate language asymmetry, but paraphrases, morphology, and cross-language queries had serious losses. Of 15 topical hard no-answer cases, each displayed A/B point abstained on 13; all 14 other no-answer cases abstained. The KB's -1.8 threshold was only a fixed reference; it rejected still more valid searches and is not transferable to meeting search.

Strategy B did not correct an E5 Top1 mistake at -2.5. It changed two correct Top1 meetings into wrong results (M19A Q05 and Q11) and 20 into abstentions. Its two no-answer false positives illustrate the passage-support problem: T35 asks for a **30-day Redis reminder-job retention decision**, but the accepted B28 chunk says to retain warning logs for **14 days**; T38 asks whether MinIO archives were made public, but the accepted B22 chunk only locates MinIO access logs on an old disk. A's false positives include T39, where a token-expiry test with a different due date is mistaken for a promised refresh-token change by Friday, and T50, where a decision to **retain** the old image is mistaken for a decision to delete it. False negatives include T05 (supporting B03 Top1, logit -3.86), T09 (supporting B15 Top1, -9.06), and T24 (supporting B06 Top1, -2.97). T11's relevant meeting was E5 Top2 and its BGE logit was -8.83, so neither strategy recovered it at the safety points.

The latency report in the local pair file separates E5 query embedding, in-process vector ranking, warm BGE Top1/Top3 batches, total per-query time, and first BGE call including local model load and warmup. The first BGE call took **1,546 ms** with model weights already present locally. Across 145 undisputed development queries, E5 query embedding was p50/mean/p95 **7.5/7.7/9.7 ms** and vector ranking **1.9/2.0/2.5 ms**. Warm BGE Top1 batches took **78.8/80.0/96.8 ms**, making estimated Top1 query totals **88.2/89.6/109.3 ms**. Warm Top3 batches took **184.8/204.7/275.9 ms**, making Top3 totals **194.2/214.4/285.9 ms**. These are local CPU timings, substantially slower than roughly 20 ms lexical and 12 ms ungated E5 search; startup is not folded into one arbitrary query. No database connection, synthetic row insert, cleanup, or schema/vector mutation was needed for this in-memory development evaluation.

**Development decision: NO-GO.** No M19B.2 threshold, strategy, policy SHA, or final blind dataset was frozen. The new-blind workflow was conditional on a viable development policy; creating and running a blind set now would turn it into another development set without a defensible candidate to validate. Consequently blind dataset counts/SHA and lexical, E5, and E5+BGE blind metrics are not applicable. Production PostgreSQL FTS and the existing M19B.1 historical results remain unchanged. Further work would need passage-level answerability improvements and fresh development evidence before a separately frozen blind test.
