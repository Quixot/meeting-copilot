import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const { MeetingHistoryList, MeetingHistoryDetail, MeetingHistoryView } = await server.ssrLoadModule("/src/MeetingHistoryView.tsx");
  const { listMeetings, getMeeting } = await server.ssrLoadModule("/src/meetingHistoryApi.ts");
  const { AudioTransport } = await server.ssrLoadModule("/src/audioTransport.ts");
  if (process.env.M18B_LIVE_MEETING_ID) {
    const liveId = process.env.M18B_LIVE_MEETING_ID;
    const liveList = await listMeetings();
    assert.ok(liveList.some((meeting) => meeting.id === liveId));
    const liveDetail = await getMeeting(liveId);
    assert.equal(liveDetail.artifact_status, "ready");
    assert.equal(liveDetail.transcript.length, 2);
    assert.match(renderToStaticMarkup(React.createElement(MeetingHistoryDetail, { meeting: liveDetail })), /Accepted Transcript|Summary/);
    console.log("Live desktop history API/rendering after backend restart verified.");
  }
  const older = { id: "older", title: "Older meeting", started_at: "2026-10-01T10:00:00Z", ended_at: "2026-10-01T11:00:00Z", artifact_status: "ready" };
  const newer = { id: "newer", title: "Newer meeting", started_at: "2026-10-02T10:00:00Z", ended_at: "2026-10-02T11:00:00Z", artifact_status: "failed" };
  const render = (element) => renderToStaticMarkup(element);

  assert.match(render(React.createElement(MeetingHistoryList, { meetings: [], selectedId: null, onSelect() {} })), /No completed meetings yet/);
  const list = MeetingHistoryList({ meetings: [newer, older], selectedId: "newer", onSelect(id) { selected = id; } });
  let selected = null;
  const listHtml = render(list);
  assert.ok(listHtml.indexOf("Newer meeting") < listHtml.indexOf("Older meeting"));
  assert.match(listHtml, /aria-current="true"/);
  list.props.children[0].props.children.props.onClick();
  assert.equal(selected, "newer");

  const detail = {
    ...newer, artifact_status: "ready",
    transcript: [
      { sequence: 1, source: "microphone", text: "Second raw accepted line." },
      { sequence: 0, source: "system", text: "First raw accepted line." },
    ],
    artifact: {
      summary: "The team chose Redis.",
      decisions: [{ text: "Use Redis." }],
      action_items: [{ text: "Update queue.", owner: null, due: null }],
      unresolved_questions: [{ text: "Who reviews?" }],
    },
  };
  const detailHtml = render(React.createElement(MeetingHistoryDetail, { meeting: detail }));
  assert.ok(detailHtml.indexOf("First raw accepted line") < detailHtml.indexOf("Second raw accepted line"));
  for (const text of ["The team chose Redis", "Use Redis", "Update queue", "Who reviews"]) assert.match(detailHtml, new RegExp(text));
  assert.doesNotMatch(detailHtml, /Owner:|Due:/);
  assert.match(render(React.createElement(MeetingHistoryDetail, { meeting: { ...detail, artifact_status: "failed", artifact: null } })), /transcript is saved/);
  assert.match(render(React.createElement(MeetingHistoryDetail, { meeting: { ...detail, artifact_status: "generating", artifact: null } })), /Generating meeting summary/);
  assert.match(render(React.createElement(MeetingHistoryView, { refreshKey: 0 })), /Meeting History/);

  const originalFetch = globalThis.fetch;
  const requests = [];
  globalThis.fetch = async (url) => {
    requests.push(url);
    return { ok: true, json: async () => url.includes("?limit") ? [newer, older] : detail };
  };
  try {
    assert.deepEqual(await listMeetings(), [newer, older]);
    assert.deepEqual(await getMeeting("newer"), detail);
    assert.match(requests[0], /\/api\/meetings\?limit=20&offset=0$/);
    assert.match(requests[1], /\/api\/meetings\/newer$/);
    globalThis.fetch = async () => ({ ok: false, status: 503 });
    await assert.rejects(listMeetings(), /Meeting History request failed/);
  } finally {
    globalThis.fetch = originalFetch;
  }

  class FakeSocket {
    static OPEN = 1;
    static sockets = [];
    readyState = 1;
    listeners = new Map();
    constructor() { FakeSocket.sockets.push(this); }
    addEventListener(type, listener) { this.listeners.set(type, listener); }
    send() {}
    close() { this.readyState = 3; this.listeners.get("close")?.(); }
    emit(type, data) { this.listeners.get(type)?.({ data: JSON.stringify(data) }); }
  }
  globalThis.WebSocket = FakeSocket;
  globalThis.window = globalThis;
  const completed = [];
  const noop = () => undefined;
  const transport = new AudioTransport("microphone", {
    onLevel: noop, onState: noop, onError: noop, onSpeechState: noop,
    onTranscript: noop, onTranscriptionError: noop, onContext: noop, onContextError: noop,
    onSuggestionStarted: noop, onSuggestions: noop, onSuggestionError: noop,
    onArtifactStarted: noop, onArtifactUpdated: noop, onArtifactError: noop,
    onMeetingCompleted: (id) => completed.push(id),
  });
  const started = transport.start("ws://unused", { meetingSessionId: "meeting-a", activeSkillIds: [] });
  const socket = FakeSocket.sockets.at(-1);
  socket.emit("open");
  socket.emit("message", { type: "audio.status", source: "microphone", status: "streaming" });
  await started;
  transport.stop();
  socket.emit("message", { type: "audio.stop.completed", session_id: "meeting-a", meeting_completed: true });
  assert.deepEqual(completed, ["meeting-a"]);
  assert.equal(socket.readyState, 3);
  console.log("Meeting history UI and completion refresh verified.");
} finally {
  await server.close();
}
