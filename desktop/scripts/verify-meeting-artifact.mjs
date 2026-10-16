import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const lifecycle = await server.ssrLoadModule("/src/artifactLifecycle.ts");
  const { MeetingArtifactPanel } = await server.ssrLoadModule("/src/MeetingArtifactPanel.tsx");
  const { SuggestionsPanel } = await server.ssrLoadModule("/src/SuggestionsPanel.tsx");
  const { RelevantContext } = await server.ssrLoadModule("/src/RelevantContext.tsx");
  const { AudioTransport } = await server.ssrLoadModule("/src/audioTransport.ts");
  const { newArtifactSession, artifactStarted, artifactUpdated, artifactFailed } = lifecycle;
  const session = "meeting-a";
  const artifact = {
    summary: "The team chose Redis and assigned follow-up work.",
    decisions: [{ text: "Use Redis as the queue broker." }],
    action_items: [
      { text: "Update worker config.", owner: "Alex", due: "Friday" },
      { text: "Check MinIO bucket settings.", owner: null, due: null },
    ],
    unresolved_questions: [{ text: "Who will review the migration plan?" }],
  };
  const render = (state) => renderToStaticMarkup(
    React.createElement(MeetingArtifactPanel, { lifecycle: state }),
  );

  let state = newArtifactSession(session);
  assert.equal(render(state), "");
  assert.equal(artifactStarted(state, "old-meeting"), state);
  state = artifactStarted(state, session);
  assert.match(render(state), /Generating meeting summary/);
  assert.equal(artifactStarted(state, session), state);
  assert.equal(artifactUpdated(state, "old-meeting", artifact), state);
  state = artifactUpdated(state, session, artifact);
  let html = render(state);
  assert.match(html, /Meeting Summary/);
  assert.match(html, /The team chose Redis/);
  assert.match(html, /Decisions/);
  assert.match(html, /Use Redis as the queue broker/);
  assert.match(html, /Action Items/);
  assert.match(html, /Update worker config/);
  assert.match(html, /Owner: Alex/);
  assert.match(html, /Due: Friday/);
  assert.match(html, /Check MinIO bucket settings/);
  assert.equal((html.match(/Owner:/g) ?? []).length, 1);
  assert.equal((html.match(/Due:/g) ?? []).length, 1);
  assert.match(html, /Open Questions/);
  assert.match(html, /Who will review the migration plan/);
  assert.equal(artifactUpdated(state, session, artifact), state);
  assert.equal(artifactFailed(state, session), state);

  let emptyOptional = newArtifactSession("meeting-empty-sections");
  emptyOptional = artifactStarted(emptyOptional, "meeting-empty-sections");
  emptyOptional = artifactUpdated(emptyOptional, "meeting-empty-sections", {
    summary: "The team discussed deployment.", decisions: [], action_items: [], unresolved_questions: [],
  });
  html = render(emptyOptional);
  assert.match(html, /The team discussed deployment/);
  assert.doesNotMatch(html, /Decisions|Action Items|Open Questions/);

  let failed = artifactStarted(newArtifactSession("meeting-failed"), "meeting-failed");
  failed = artifactFailed(failed, "meeting-failed");
  assert.match(render(failed), /Meeting summary is unavailable/);
  assert.equal(artifactUpdated(failed, "meeting-failed", artifact), failed);
  assert.equal(render(newArtifactSession("meeting-new")), "");

  const suggestions = renderToStaticMarkup(React.createElement(SuggestionsPanel, {
    lifecycle: { sessionId: session, current: null, displayed: null, history: [], lastGeneration: 0 },
    skills: [], historyExpanded: false, onHistoryToggle() {},
  }));
  const context = renderToStaticMarkup(React.createElement(RelevantContext, { update: { results: [] } }));
  assert.match(suggestions, /Suggestions/);
  assert.match(context, /Relevant Context/);

  class FakeSocket {
    static OPEN = 1;
    static sockets = [];
    readyState = 1;
    listeners = new Map();
    sent = [];
    constructor() { FakeSocket.sockets.push(this); }
    addEventListener(type, listener) { this.listeners.set(type, listener); }
    send(data) { this.sent.push(data); }
    close() { this.readyState = 3; this.listeners.get("close")?.(); }
    emit(type, data) { this.listeners.get(type)?.({ data: JSON.stringify(data) }); }
  }
  globalThis.WebSocket = FakeSocket;
  globalThis.window = globalThis;
  state = newArtifactSession("meeting-transport");
  const callbacks = {
    onLevel() {}, onState() {}, onError() {}, onSpeechState() {}, onTranscript() {},
    onTranscriptionError() {}, onContext() {}, onContextError() {},
    onSuggestionStarted() {}, onSuggestions() {}, onSuggestionError() {},
    onArtifactStarted(sessionId) { state = artifactStarted(state, sessionId); },
    onArtifactUpdated(sessionId, value) { state = artifactUpdated(state, sessionId, value); },
    onArtifactError(sessionId) { state = artifactFailed(state, sessionId); },
  };
  const firstTransport = new AudioTransport("system", callbacks);
  const firstStarted = firstTransport.start("ws://unused", {
    meetingSessionId: "meeting-transport", activeSkillIds: [],
  });
  const firstSocket = FakeSocket.sockets.at(-1);
  firstSocket.emit("open");
  firstSocket.emit("message", { type: "audio.status", source: "system", status: "streaming" });
  await firstStarted;
  firstTransport.stop();
  firstSocket.emit("message", {
    type: "audio.stop.completed", session_id: "meeting-transport", meeting_completed: false,
  });
  assert.equal(state.status, "idle");
  assert.equal(firstSocket.readyState, 3);

  const transport = new AudioTransport("microphone", callbacks);
  const started = transport.start("ws://unused", { meetingSessionId: "meeting-transport", activeSkillIds: [] });
  const socket = FakeSocket.sockets.at(-1);
  socket.emit("open");
  socket.emit("message", { type: "audio.status", source: "microphone", status: "streaming" });
  await started;
  transport.stop();
  transport.stop();
  assert.equal(socket.sent.filter((item) => item.includes("audio.stop")).length, 1);
  assert.equal(socket.readyState, 1);
  socket.emit("message", { type: "meeting.artifact.started", session_id: "meeting-transport" });
  assert.equal(state.status, "generating");
  socket.emit("message", { type: "meeting.artifact.updated", session_id: "meeting-transport", artifact });
  socket.emit("message", { type: "meeting.artifact.updated", session_id: "meeting-transport", artifact });
  assert.equal(state.status, "ready");
  assert.deepEqual(state.artifact, artifact);
  socket.emit("message", { type: "audio.stop.completed", session_id: "meeting-transport", meeting_completed: true });
  assert.equal(socket.readyState, 3);
  state = newArtifactSession("meeting-new");
  socket.emit("message", { type: "meeting.artifact.started", session_id: "meeting-transport" });
  assert.equal(state.status, "idle");
  transport.stop(false);
  console.log("Meeting artifact lifecycle verified.");
} finally {
  await server.close();
}
