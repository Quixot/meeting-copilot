# M18A post-meeting artifact

An explicit `audio.stop` keeps that source's WebSocket open until final accepted
transcription finishes. The first source to stop leaves the shared meeting
active. When the final source stops, the backend closes live retrieval and
Suggestions, snapshots the quality-accepted transcript, and runs the separate
meeting artifact provider once. A WebSocket disconnect without an explicit stop
only cleans up; it does not generate an artifact. Duplicate stops have no
second provider call.

Only accepted transcript utterances enter the artifact request. They retain
their order and `Me`/`Others` channel labels. Retrieval-only transcript repairs
are never substituted, and KB context is not supplied. Sessions with fewer
than 12 accepted words skip generation. The deterministic preparation layer
keeps the most recent whole utterances within `ARTIFACT_MAX_TRANSCRIPT_CHARS`
(default 12,000 characters); if one utterance exceeds the limit, it keeps its
tail with an explicit omission marker. Logs report the accepted utterance count,
payload size, and truncation flag without logging the meeting text at INFO.

`ARTIFACT_PROVIDER` selects `fake` or `openai_compatible` and defaults to the
existing `SUGGESTION_PROVIDER` selection. Separate `ARTIFACT_BASE_URL`,
`ARTIFACT_MODEL`, `ARTIFACT_API_KEY`, and `ARTIFACT_TIMEOUT_SECONDS` settings
can override the corresponding suggestion-provider settings. The strict
structured response contains `summary`, `decisions`, `action_items` with
nullable `owner` and `due`, and `unresolved_questions`. Parsing rejects extra
fields and oversized lists. Normalization trims text, removes empty and
duplicate items, and requires a nonempty summary. Owners and due values absent
from the supplied transcript are removed; speaking as `Me` or `Others` does not
establish an owner. The prompt forbids invented facts and separates discussion
from decisions. The model's prose still requires human review for factual
accuracy.

The final source receives `meeting.artifact.started` followed by
`meeting.artifact.updated` or `meeting.artifact.error`, each tagged with the
session ID, then `audio.stop.completed`. Provider failure does not stop meeting
completion or erase the live transcript. The desktop has an independent
session-scoped artifact state and Meeting Summary panel. It ignores duplicate
or old-session events, hides empty optional sections, and clears the artifact
when a new meeting starts. M18A stores no artifacts in the database; they exist
only in the completed desktop session until the next meeting or app exit.

## Controlled live validation (2026-10-16)

With a fresh in-process meeting session, the local GPT-OSS provider returned
one explicit Redis decision, two separate actions, Alex and Friday only on the
stated worker task, and the open migration-review question. The event sequence
was `started → updated`; a duplicate final stop did not generate again. A
separate discussion-only transcript yielded no decision. A short session
skipped the provider, and a controlled provider failure emitted `error` while
the session still completed. Native Windows Electron/Vite launched. Desktop
artifact rendering and lifecycle were verified with deterministic transport
events; the real provider event was inspected at the backend transport boundary
and was not injected into the running desktop UI.
