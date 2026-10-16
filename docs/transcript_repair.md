# M14B–M14D: guarded semantic transcript repair, re-retrieval, and provenance

M14A's measured CORE hotword glossary improved terminology recognition but left live errors: English `backend` became `pecan`, Russian `frontend` became `Content`, and earlier utterances produced `Axis Token`, `excess token`, `Агент`, or `Компания` in place of intended domain terms. M14B measured whether a narrow language model can repair these errors without introducing meaning. M14C adds an explicit opt-in, conditional retrieval fallback; repair remains disabled by default.

## Boundary and contract

Raw STT output remains immutable evidence. Model proposal, effective guarded repair, and retrieval query are separate representations, never edits of `transcript.completed` or the Live Transcript UI. M14B evaluated proposals and effective repairs offline; M14C may use an accepted effective repair as a retrieval-only query.

`TranscriptRepairProvider.repair(RepairRequest)` receives only raw text, `en` or `ru` language, and project vocabulary. The default vocabulary is the shared M14A `CORE_GLOSSARY` constant. The request schema forbids extra fields; no Knowledge Base passages, Skills, Suggestions, repository-derived terms, or previous model output are supplied. KB facts would encourage the model to answer or fill in missing meaning instead of transcribing what was said.

The model-facing structured output contains only `repaired_text`, `changed`, and confidence in `[0, 1]`. The application constructs the domain result with `raw_text=request.raw_text`; the model cannot supply or edit that field. It derives ordered `from`/`to` provenance from the two texts using a standard-library token diff. Insertions have an empty `from`, deletions have an empty `to`, and every emitted span is an actual textual difference. The diff uses the neutral `text_edit` type and does not guess domain or semantic categories. `changed=false` requires an empty change list and `repaired_text` **exactly equal** to `raw_text`. `changed=true` requires different text and a nonempty derived change list. The evaluator's normalized target-match metric does not relax this exact contract.

The model **proposes** a repair; a deterministic policy decides the **effective result**. A changed proposal must introduce a new occurrence of a term from the shared CORE glossary through a real source-to-target edit. It cannot merely change punctuation, casing, or style; lexical edits outside the canonical restoration are rejected. The policy also rejects an unanchored `content` → `frontend` guess in an ordinary English statement. This is a deliberately narrow domain-term gate, not a general test of semantic equivalence. It uses no LLM, KB content, embedding, or retrieval call. If policy rejects a structurally valid proposal, the effective result has the original raw text, `changed=false`, and no changes. The result retains `proposal_status=policy_rejected`, the proposed text and changed flag, and a rejection reason. Accepted and unchanged proposals have their own statuses. Model confidence is retained as diagnostic telemetry; **self-reported confidence is uncalibrated and is not a safety gate**.

The provider prompt says the input raw text is immutable and asks only for a proposed repaired representation. This layer repairs evidenced ASR errors that damage meaning; it is not a copyeditor. Already-correct meaning and terms must remain **exactly** unchanged. It asks for the smallest possible edit, preserving unrelated words, punctuation, capitalization, and spelling variants outside the corrupted term. Punctuation-only, casing-only, grammar/style-only, translation/transliteration, and merely more natural rewrites are forbidden. Examples contrast `Axis Token` → `access token` with an overedited sentence, and `Content` → `Frontend` with the non-canonical `Контент` substitution. The prompt also forbids answers, factual additions, completed thoughts, new requirements, and speculative resolution of ambiguous speech. It prefers unchanged text under uncertainty. The output is strict JSON without free-form reasoning. These checks are guardrails, not a proof of semantic safety: human review remains necessary, especially for fluent but incorrect replacements.

## Providers and configuration

The fake provider returns identity unless tests inject specific structured outcomes; injected changes pass through the same deterministic policy. The OpenAI-compatible provider uses the existing local LM Studio style, a lazy client, structured JSON response, and temperature 0. Neither is wired to the Suggestions abstraction. Live M14C fallback and real evaluation require explicit `TRANSCRIPT_REPAIR_ENABLED=true`; the default is false. `TRANSCRIPT_REPAIR_PROVIDER` defaults to `fake`, so select `openai_compatible` explicitly for a real local pilot. Optional settings are `TRANSCRIPT_REPAIR_BASE_URL` (default `http://127.0.0.1:1234/v1`), `TRANSCRIPT_REPAIR_MODEL` (default `openai/gpt-oss-20b`), `TRANSCRIPT_REPAIR_API_KEY` (default `lm-studio`), and `TRANSCRIPT_REPAIR_TIMEOUT_SECONDS` (default `20`). The configured timeout bounds the live repair attempt. Use exported environment variables or your local shell; no portable configuration enables repair implicitly.

## Text-only evaluation

The [manifest](../backend/data/transcript_repair_eval/manifest.jsonl) has 17 fixed cases: six required repairs, four already-correct domain utterances, four ordinary controls, and three ambiguous controls. It includes the M14A residual examples and deliberately valid uses of `content` and `Компания` that must remain unchanged. Each case records language, category, raw text, and expected text. The evaluator reports raw text, model-proposed text and changed flag, confidence, policy status and rejection reason, effective repaired text, deterministic changes, expected text, pass/fail reason, and a non-minimal-edit flag per case. Proposal scoring and effective scoring remain separate.

Aggregate effective-result metrics remain separate: required-repair success, correct-domain preservation, ordinary-control preservation, ambiguous-case preservation, unnecessary surface changes, unsupported additions, wrong semantic changes, exact target match, and normalized target match. The report also counts accepted repairs, rejected repairs, unsafe proposals blocked, and non-minimal accepted proposals, plus separate proposal-quality metrics. Extra punctuation/casing alongside an otherwise valid glossary repair is flagged as non-minimal rather than automatically rejected. Punctuation/casing-only edits to preservation cases reduce preservation even when normalized target text still matches. A wrong semantic change, unsupported addition, or preservation failure in the **effective** output classifies the run **UNSAFE**. With safe controls, at least 80% required-repair success is **STRONG WIN**, some success is **MIXED**, and zero success is **NO BENEFIT**. A missed repair is preferable to a false repair. Token checks catch some unsupported additions and novel substitutions; manual review must still assess facts, intent, and plausible unlisted substitutions before considering adoption.

## First GPT-OSS evaluation and safety decision

The first real run, before this deterministic safety boundary, achieved **3/6** required repairs and **11/11** preservation cases (4 correct-domain, 4 ordinary, 3 ambiguous). It recorded one unsupported addition and one wrong semantic change, so the run was **UNSAFE** despite high model-reported confidence. The unsafe proposal changed `Content обращается к FastAPI после входа пользователя.` to `Контент обращается к FastAPI после входа пользователя.` rather than restoring `Frontend`. `pecan` → `backend`, `excess token` → `access token`, and `Axis Token` → `access token` succeeded; `Агент` and `Компания` → `Backend` were missed. This remains historical evidence; the report was not overwritten.

## Second GPT-OSS evaluation: guarded M14B.1 checkpoint

The second manual run used `openai/gpt-oss-20b` through LM Studio's OpenAI-compatible endpoint. Its **effective** results were **4/6** required repairs; **4/4** correct-domain, **4/4** ordinary-control, and **3/3** ambiguous-case preservation; zero unsupported additions, wrong semantic changes, and unnecessary surface changes. The policy accepted four repairs, rejected two proposals, and blocked one unsafe proposal. No accepted repair was non-minimal. Exact and normalized target match were both **15/17**. The evaluator decision is **MIXED**, not STRONG WIN.

The successful effective repairs restored `pecan` → `backend`, `excess token` → `access token`, `Content` → `Frontend`, and `Axis Token` → `access token`. The tighter minimum-edit prompt also avoided the earlier unnecessary punctuation and orthography edits in the `Axis Token` sentence.

The first miss left `Агент написан на FastAPI.` unchanged instead of recovering `Backend написан на FastAPI.` In the other miss, the provider changed only `Access Token` casing in `Компания обновляет Access Token до истечения срока.`; the policy rejected that proposal, leaving the effective text unchanged rather than inventing `Backend`.

The clearest safety case was the ambiguous `How long does it live?` The provider proposed `How long does access token live?` with confidence **0.9**. The policy classified the added domain interpretation as an unrelated lexical edit and returned the original sentence unchanged. Project vocabulary can bias a provider, and its self-reported confidence is not calibrated safety evidence. Application-side validation is necessary. Provider proposal quality remains imperfect; this small 17-case result supports only a future **conditional** pilot of the guarded effective repair. It does not establish general semantic-repair accuracy.

From WSL2, with the backend environment on the Linux filesystem, inspect the corpus without constructing or calling a provider:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
uv run meeting-copilot-transcript-repair-eval --manifest data/transcript_repair_eval/manifest.jsonl --provider openai_compatible --dry-run
```

To evaluate the local GPT-OSS setup **manually**, after starting LM Studio yourself and confirming its address:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
TRANSCRIPT_REPAIR_ENABLED=true TRANSCRIPT_REPAIR_BASE_URL="http://192.168.1.68:1234/v1" TRANSCRIPT_REPAIR_MODEL="openai/gpt-oss-20b" \
  uv run meeting-copilot-transcript-repair-eval \
    --manifest data/transcript_repair_eval/manifest.jsonl \
    --provider openai_compatible \
    --output data/transcript_repair_eval/results/gpt-oss-report.json
```

The output path is ignored by Git. `--help` and `--dry-run` never load or call the model. No real provider run is implied by the fake baseline.

## M14C: conditional semantic re-retrieval

The existing TranscriptQualityGate must accept an utterance before it enters reasoning history or can be repaired. Since M15C, the normal path is **STT → isolated retrieval query (current, plus immediately previous only for a v1 referential signal) → E5 retrieval → BGE relevance → context**. When BGE accepts any context, the cycle ends without a repair call. The fallback is eligible only with repair explicitly enabled, BGE enabled, the first retrieval and relevance pass completed successfully, and **zero final accepted context items**. Under the default strategy, repair receives the raw current utterance; a second pass uses the repaired current utterance and the original previous utterance only if the same v1 query policy requires it. Low E5 similarity, a near-threshold BGE score, or a silent Suggestion is not itself a trigger.

The fallback path is **zero accepted context → one guarded repair attempt → accepted changed text → second E5 retrieval → the same BGE gate → context**. Both passes use the same candidate K, model, threshold, and maximum context. An unchanged or policy-rejected repair leaves the original no-context outcome. Malformed output, provider errors, and timeouts fail open to that same outcome. A second pass with no BGE-accepted result also leaves context empty; no third pass or recursive repair occurs. The repaired text is a retrieval-only semantic interpretation: the raw `transcript.completed` event, stored meeting utterance, `context.updated.query`, and Suggestions history remain raw. Future work may decide whether Suggestions should explicitly receive accepted repaired interpretations.

The debounced retriever treats the first pass, repair, and second pass as one generation. A newer transcript or session close cancels and invalidates the older cycle, including a provider or retriever that completes after cancellation. Structured cycle logs give first/second accepted counts, fallback and provider invocation flags, proposal status, effective changed flag, context source (`first_pass`, `repaired_second_pass`, or `none`), and E5/BGE/provider timings. They do not include KB document bodies or API keys. Existing candidate-level relevance logs remain in place.

For a **manual** local-HQ pilot, start LM Studio separately, retain the existing BGE configuration (including threshold `-1.8`), and export:

```bash
cd /mnt/c/dev/meeting-copilot
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
export TRANSCRIPT_REPAIR_ENABLED=true
export TRANSCRIPT_REPAIR_PROVIDER=openai_compatible
export TRANSCRIPT_REPAIR_BASE_URL=http://192.168.1.68:1234/v1
export TRANSCRIPT_REPAIR_MODEL=openai/gpt-oss-20b
# The local launcher retains the established local-HQ STT, E5, and BGE settings.
./scripts/run-local.sh
```

### Completed local-HQ live validation

| Utterance | First pass | Repair | Second pass and final source |
| --- | --- | --- | --- |
| FastAPI statement | Relevant context found | Provider not called | No second retrieval; `context_source=first_pass` |
| EN `How do we check that the pecan is alive?` | 0 accepted context | Accepted `pecan` → `backend` | Second retrieval found ORION-09; `context_source=repaired_second_pass` |
| RU `Content обращается к FastAPI после входа пользователя.` | 0 accepted context | Accepted `Content` → `Frontend` | Second retrieval ran, but BGE accepted 0 context; `context_source=none` |
| Fresh-session `How long does it live?` | 0 accepted context | Fallback triggered; provider invoked; `proposal_status=unchanged` | No second retrieval; `context_source=none` |
| Correct Redis/Celery transcript | Final accepted context count 0 after relevance rejection | Unchanged | No second retrieval; `context_source=none` |

The RU `Content` case is valid M14C behavior: a safe repair does not guarantee a BGE-accepted result, and the unchanged relevance gate remains authoritative. The Redis/Celery case remains a separate [relevance false-negative backlog item](stt_terminology_live_pilot.md), not a reason to repair correct text or lower the threshold.

In the M14C pilot, before M15C changed the production query window, `How long does it live?` after a backend-health discussion reused prior health context and found ORION-09 on the **first** pass. The fresh-session result above isolates the ambiguous utterance. M15C now limits a referential query to the immediately previous accepted utterance; this historical observation remains evidence of why query-window isolation was evaluated.

## M14D: retrieval repair provenance

`context.updated` retains its original raw first-pass `query` and `results`. Only when a policy-accepted effective repair actually produced a completed second E5/BGE pass does the event also carry `transcript_repair`: `applied: true`, the repair request's immutable `raw_text`, effective `repaired_text`, ordered deterministic `changes` (`from`, `to`, `type`), `proposal_status: "accepted"`, and `query_source: "repaired_second_pass"`. Under the default M15 policy, the repair request and provenance refer only to the current raw utterance; any included previous utterance stays original in both queries. The provider's proposed text and confidence are not sent to the UI. A first-pass result, unchanged or rejected proposal, provider failure, or failed second pass has no `transcript_repair` field.

The Relevant Context panel shows a small “Adjusted for retrieval” label and the effective edits when this provenance accompanies its current result. This explains retrieval normalization; it does not correct or replace Live Transcript text, which remains raw and immutable. The panel also shows the label when a completed repaired second pass returns zero accepted context, alongside “No relevant context yet”; the label describes the query used, not relevance success. A later normal result or error replaces the panel state and removes the prior label. The backend generation guard prevents an obsolete retrieval cycle from emitting, and the desktop transport ignores messages from a stopped socket. Suggestion generation still receives only the context results. Provider confidence remains diagnostic telemetry, not a user-facing safety score.

M14D changes no transcript quality thresholds, STT profile or glossary, repair prompt or policy, E5 vectors, BGE settings, Suggestions prompt, database, or vector data.
