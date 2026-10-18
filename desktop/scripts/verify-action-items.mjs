import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const { ActionItemsView, ActionItemList } = await server.ssrLoadModule("/src/ActionItemsView.tsx");
  const { listActionItems, updateActionItem } = await server.ssrLoadModule("/src/actionItemsApi.ts");
  const { getMeeting, MeetingHistoryDetail } = {
    ...await server.ssrLoadModule("/src/meetingHistoryApi.ts"),
    ...await server.ssrLoadModule("/src/MeetingHistoryView.tsx"),
  };
  const first = {
    id: "action-1", meeting_id: "meeting-1", source_index: 0,
    text: "Update Redis concurrency", owner: "Alex", due: "Friday", status: "open",
    created_at: "2026-10-18T12:00:00Z", completed_at: null, updated_at: "2026-10-18T12:00:00Z",
    source_meeting_title: "Architecture Sync", source_meeting_ended_at: "2026-10-18T11:00:00Z",
  };
  const second = { ...first, id: "action-2", source_index: 1, text: "Review MinIO retention", owner: null, due: null };
  let changed = null;
  let opened = null;
  const list = ActionItemList({
    items: [first, second], updatingId: null,
    onChangeStatus(item) { changed = item.id; },
    onOpenMeeting(id) { opened = id; },
  });
  const html = renderToStaticMarkup(list);
  assert.ok(html.indexOf(first.text) < html.indexOf(second.text));
  assert.match(html, /Alex · Friday/);
  assert.equal((html.match(/Alex · Friday/g) ?? []).length, 1);
  assert.match(html, /From: Architecture Sync/);
  const firstEntry = list.props.children[0];
  firstEntry.props.children[0].props.onClick();
  assert.equal(changed, "action-1");
  firstEntry.props.children[2].props.onClick();
  assert.equal(opened, "meeting-1");
  assert.match(renderToStaticMarkup(React.createElement(ActionItemsView, {
    refreshKey: 0, onOpenMeeting() {},
  })), /Loading action items/);

  const originalFetch = globalThis.fetch;
  const requests = [];
  const meetingDetail = {
    id: "meeting-1", title: "Architecture Sync", artifact_status: "ready",
    started_at: "2026-10-18T10:00:00Z", ended_at: "2026-10-18T11:00:00Z",
    transcript: [], artifact: { summary: "Architecture review.", decisions: [], action_items: [], unresolved_questions: [] },
  };
  globalThis.fetch = async (url, options) => {
    requests.push({ url, options });
    return {
      ok: true,
      json: async () => url.includes("/api/meetings/") ? meetingDetail
        : options?.method === "PATCH" ? { ...first, status: "completed", completed_at: "2026-10-18T13:00:00Z" }
          : [first, second],
    };
  };
  try {
    assert.equal((await listActionItems()).length, 2);
    assert.match(requests[0].url, /\/api\/action-items\?status=open&limit=100&offset=0$/);
    assert.equal((await listActionItems("completed", 20, 2)).length, 2);
    assert.match(requests[1].url, /status=completed&limit=20&offset=2$/);
    const completed = await updateActionItem(first.id, "completed");
    assert.equal(completed.status, "completed");
    assert.equal(requests[2].options.method, "PATCH");
    assert.deepEqual(JSON.parse(requests[2].options.body), { status: "completed" });
    const openedMeeting = await getMeeting(opened);
    assert.match(renderToStaticMarkup(React.createElement(MeetingHistoryDetail, { meeting: openedMeeting })), /Architecture review/);
    globalThis.fetch = async () => ({ ok: false, status: 503 });
    await assert.rejects(listActionItems(), /Action Items request failed/);
    await assert.rejects(updateActionItem(first.id, "open"), /Action Items update failed/);
  } finally {
    globalThis.fetch = originalFetch;
  }
  console.log("Action Items rendering, navigation, and HTTP behavior verified.");
} finally {
  await server.close();
}
