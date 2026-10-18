# M20 Cross-Meeting Action Items

M18 `MeetingArtifact.action_items` remains the extraction source. M20 copies each validated artifact action, in original array order, to a persistent `meeting_action_items` workflow row:

```text
MeetingArtifact action item → materialized Action Item → user-managed status
```

M20 makes **no new AI/model call**. It does not read transcripts, transcript repair, or Knowledge Base context to create tasks. `text`, `owner`, and free-form `due` are copied exactly from the validated artifact. The source meeting remains the provenance; the Action Items view opens its existing Meeting History detail. No task text or owner/due editing is offered.

## Persistence and behavior

Additive Alembic revision `0005_meeting_action_items` creates a row with UUID `id`, `meeting_id` (foreign key with cascade delete), zero-based `source_index`, extracted `text`/nullable `owner`/nullable `due`, `status`, and creation/update/completion timestamps. Database constraints allow only `open` or `completed` and enforce `UNIQUE(meeting_id, source_index)`. Text is not used as identity, so identical tasks at different source indices remain distinct. A repeat artifact store or backfill insert cannot duplicate or reset a task's completed state.

Meeting artifact persistence and action materialization share one transaction. A zero-action artifact inserts no tasks. A failed provider inserts no artifact or tasks. If task insertion fails, the artifact transaction rolls back; the already persisted meeting and accepted transcript remain, and artifact status becomes `failed` through the existing completion callback. This avoids a `ready` artifact with missing tasks. Artifact regeneration/synchronization is not part of M20.

`GET /api/action-items?status=open&limit=20&offset=0` defaults to open tasks; `status=completed` and `status=all` are also available. `PATCH /api/action-items/{id}` accepts only `{"status":"completed"}` or `{"status":"open"}`. Completing sets `completed_at`; reopening clears it. Repeating the same status leaves that timestamp unchanged. Unknown IDs return 404, unsupported status and extra editing fields return 422. Results include source meeting ID/title/end time and sort by meeting end time descending, meeting ID descending, then source index ascending. `due` is free-form text such as “Friday”, so it is displayed verbatim and never parsed or used for sorting.

The desktop has a separate Action Items view with Open/Completed tabs, Refresh, loading/empty/failure states, and a source meeting button. It waits for PATCH confirmation before moving a task between tabs. Opening a source meeting reuses Meeting History detail; persisted task state is not a live meeting WebSocket event. Refreshing the view after a newly completed meeting is sufficient; no polling was added.

## Existing meetings and migration safety

Migration `0005` adds only the new table and index; it does **not** silently rewrite existing meetings. Once an explicitly selected database is migrated, run the idempotent backfill command to materialize actions from historical `ready` artifacts:

```bash
cd backend
UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend" uv run python -m meeting_copilot_backend.action_items_backfill \
  --database-url 'postgresql+asyncpg://meeting_copilot:meeting_copilot@127.0.0.1:5432/meeting_copilot_test' \
  --apply
```

The command requires an explicit PostgreSQL async URL and `--apply`. A database without a `_test` suffix additionally requires `--allow-non-test-database`; use that only for a separately planned migration/backfill of that named environment. The backfill validates each stored artifact, inserts by source index, and reports created versus already existing rows. It preserves user statuses on repeat runs and fails rather than silently skipping malformed artifacts. No normal development database migration or backfill was performed in M20 implementation.

Guarded integration tests and migration smoke use only an explicit `KB_TEST_DATABASE_URL` ending in `_test`. The M20 smoke used `meeting_copilot_test`, which was empty of meeting rows before migration; test rows are removed afterward. Knowledge Base tables and vectors, production lexical meeting search, and earlier artifact extraction semantics remain unchanged.
