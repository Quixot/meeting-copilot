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
