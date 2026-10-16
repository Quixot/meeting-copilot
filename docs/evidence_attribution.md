# Suggestion evidence attribution

## Contract before M17

`context.updated.results` supplies retrieved KB chunks, including `chunk_id`,
`filename`, `section`, and `page_number`. The meeting session passes that result
list to `SuggestionCoordinator`, which creates a `SuggestionRequest` for one
generation. The provider renders each item as `[K1]`, `[K2]`, and so on. Its
strict structured output already requires an `evidence_refs` string array for
each suggestion; these are context-local keys, not free-form citation text.
The provider maps recognized keys to chunk IDs from that request. Unknown keys
are ignored. Grounded categories with no recognized key are dropped; other
categories may have no evidence. Skills appear in a separate prompt section and
do not supply KB evidence keys.

The domain `Suggestion` has an `evidence_chunk_ids` list, so it can name several
chunks from one or several documents. Before M17, duplicate references were not
removed. The transport payload adds display-safe `evidence` objects by looking
up those chunk IDs in that generation's context. Each object has `chunk_id`,
`filename`, `section`, and `page_number`; it does not contain document text.
`suggestion.updated` carries both the chunk IDs and full evidence objects.
The desktop transport accepts that payload, and the M16 lifecycle stores the
suggestion objects in the displayed generation and completed history. Session
reset clears both. The card showed the source details for one evidence object,
but only a numeric count for two or more. The same retrieved chunk could also
be rendered twice if the model repeated its reference. The provider cannot
make an unknown `K` key resolve to a KB source, although its suggestion text
itself remains model-generated and is not fact-checked by this mapping.

## M17 contract

For each generation, the retrieved context list becomes a `SuggestionRequest`.
The provider prompt labels its passages with context-local `K` keys; the
structured response remains `evidence_refs: string[]`. A suggestion can select
one or several keys. The backend resolves each key only through that request's
mapping and retains the first occurrence of each distinct chunk ID in the
model's reference order. Unknown keys are dropped. A mix of valid and invalid
keys retains the valid sources; if none remain, grounded categories are dropped
and conversational categories keep their existing optional-evidence behavior.
The model cannot cite an arbitrary KB source through this field.

Before emitting `suggestion.updated`, the backend validates chunk IDs against
the captured context again, removes duplicates, and attaches authoritative
`chunk_id`, `filename`, `section`, and `page_number` objects. The payload keeps
each supporting chunk, including separate chunks from one document. The UI
shows one source inline or a list for several sources; repeated filenames are
numbered as passages. It does not receive document bodies, BGE scores, or raw
similarity. Evidence is provenance, not model confidence. Completed suggestion
cards and their evidence remain scoped to their generation and meeting session
under the existing M16 lifecycle rules. Active Skills remain separate user
guidance and cannot provide evidence keys.

Debug logs record the generation ID, supplied context count, model refs,
accepted unique ref count, and invalid refs without logging prompt or document
contents at INFO.

## Live validation (2026-10-16)

Read-only E5 search over the existing 12-document ORION corpus followed by the
unchanged local BGE gate accepted ORION-09 alone for a health query and ORION-06
plus ORION-08 for a combined uploaded-file/background-work query. In fresh
in-process meeting sessions, GPT-OSS returned a health suggestion citing the
ORION-09 chunk and a combined MinIO/Celery/Redis suggestion citing both
authoritative chunks. A further fresh session completed those two generations
in sequence, with the first payload retaining ORION-09 and the second retaining
ORION-06 and ORION-08. The native Windows Electron/Vite frontend launched;
its transport, card rendering, history, and session behavior were checked with
deterministic suggestion events. The real provider events were inspected at the
backend transport boundary, not injected into the running desktop UI.
