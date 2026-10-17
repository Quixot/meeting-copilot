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
