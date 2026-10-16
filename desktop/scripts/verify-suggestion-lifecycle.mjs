import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const lifecycle = await server.ssrLoadModule("/src/suggestionLifecycle.ts");
  const { SuggestionsPanel } = await server.ssrLoadModule("/src/SuggestionsPanel.tsx");
  const { AudioTransport } = await server.ssrLoadModule("/src/audioTransport.ts");
  const {
    newSuggestionSession, suggestionStarted, suggestionCompleted, suggestionFailed,
    SUGGESTION_HISTORY_LIMIT,
  } = lifecycle;
  const session = "session-a";
  const first = {
    id: "card-a", kind: "technical_risk", text: "Check the health endpoint.",
    evidence_chunk_ids: ["chunk-9"],
    evidence: [{ chunk_id: "chunk-9", filename: "ORION-09", section: "Health", page_number: null }],
  };
  const second = { id: "card-b", kind: "question", text: "Who owns the fix?", evidence_chunk_ids: [] };
  const combined = {
    id: "card-c", kind: "fact", text: "Use Redis workers and MinIO objects.",
    evidence_chunk_ids: ["chunk-8", "chunk-6"],
    evidence: [
      { chunk_id: "chunk-8", filename: "ORION-08", section: "Celery and Redis", page_number: null },
      { chunk_id: "chunk-6", filename: "ORION-06", section: "MinIO", page_number: null },
    ],
  };
  const sameDocument = {
    ...combined,
    evidence_chunk_ids: ["chunk-8", "chunk-8b"],
    evidence: [
      combined.evidence[0],
      { chunk_id: "chunk-8b", filename: "ORION-08", section: "Queues", page_number: 2 },
    ],
  };
  const render = (state, expanded = false) => renderToStaticMarkup(
    React.createElement(SuggestionsPanel, {
      lifecycle: state, skills: [], historyExpanded: expanded, onHistoryToggle() {},
    }),
  );

  let state = newSuggestionSession(session);
  state = suggestionStarted(state, session, "suggestion-1");
  assert.equal((render(state).match(/Generating suggestions/g) ?? []).length, 2);
  assert.equal((render(state).match(/role="status"/g) ?? []).length, 1);
  assert.doesNotMatch(render(state), /suggestion-card/);
  assert.equal(suggestionStarted(state, session, "suggestion-1"), state);

  state = suggestionCompleted(state, session, "suggestion-1", [first], 1000);
  let html = render(state);
  assert.doesNotMatch(html, /Generating suggestions/);
  assert.equal((html.match(/suggestion-card suggestion-technical_risk/g) ?? []).length, 1);
  assert.match(html, /Check the health endpoint/);
  assert.match(html, /Based on: ORION-09 · Health/);
  assert.equal(state.history.length, 0);

  const sameDocumentState = suggestionCompleted(
    suggestionStarted(newSuggestionSession(session), session, "suggestion-1"),
    session, "suggestion-1", [sameDocument], 1000,
  );
  const sameDocumentHtml = render(sameDocumentState);
  assert.match(sameDocumentHtml, /Sources:/);
  assert.match(sameDocumentHtml, /ORION-08 · Celery and Redis · Passage 1 of 2/);
  assert.match(sameDocumentHtml, /ORION-08 · Queues · Page 2 · Passage 2 of 2/);
  assert.equal((sameDocumentHtml.match(/<li>/g) ?? []).length, 2);
  assert.equal(suggestionCompleted(state, session, "suggestion-1", [first], 1001), state);
  assert.equal(suggestionStarted(state, session, "suggestion-1"), state);
  assert.equal(state.history.length, 0);

  state = suggestionStarted(state, session, "suggestion-2");
  html = render(state);
  assert.match(html, /Generating suggestions/);
  assert.match(html, /Check the health endpoint/);
  state = suggestionCompleted(state, session, "suggestion-2", [combined], 2000);
  assert.equal(state.history.length, 1);
  assert.equal(state.history[0].generationId, "suggestion-1");
  assert.deepEqual(state.displayed.suggestions[0].evidence, combined.evidence);
  assert.deepEqual(state.history[0].suggestions[0].evidence, first.evidence);
  assert.equal(suggestionCompleted(state, session, "suggestion-2", [combined], 2001), state);
  html = render(state, true);
  assert.match(html, /History \(1\)/);
  assert.match(html, /Use Redis workers and MinIO objects/);
  assert.match(html, /Check the health endpoint/);
  assert.match(html, /ORION-08 · Celery and Redis/);
  assert.match(html, /ORION-06 · MinIO/);
  assert.equal((html.match(/ORION-06 · MinIO/g) ?? []).length, 1);
  assert.match(html, /Based on: ORION-09 · Health/);
  assert.equal((html.match(/suggestion-card/g) ?? []).length, 2);

  const newer = state;
  assert.equal(suggestionStarted(state, session, "suggestion-1"), newer);
  assert.equal(suggestionCompleted(state, session, "suggestion-1", [first], 3000), newer);
  assert.equal(suggestionFailed(state, session, "suggestion-1"), newer);
  assert.equal(suggestionStarted(state, "old-session", "suggestion-3"), newer);

  state = suggestionStarted(state, session, "suggestion-3");
  state = suggestionFailed(state, session, "suggestion-3");
  html = render(state);
  assert.match(html, /Suggestions temporarily unavailable/);
  assert.equal((html.match(/role="status"/g) ?? []).length, 1);
  assert.doesNotMatch(html, /Generating suggestions/);
  assert.match(html, /Use Redis workers and MinIO objects/);
  assert.match(html, /ORION-08 · Celery and Redis/);
  assert.match(html, /ORION-06 · MinIO/);
  assert.equal(suggestionFailed(state, session, "suggestion-3"), state);
  assert.equal(suggestionCompleted(state, session, "suggestion-3", [first], 3000), state);
  state = suggestionStarted(state, session, "suggestion-4");
  assert.doesNotMatch(render(state), /Suggestions temporarily unavailable/);

  for (let number = 4; number <= 17; number += 1) {
    if (number > 4) state = suggestionStarted(state, session, "suggestion-" + number);
    state = suggestionCompleted(state, session, "suggestion-" + number, [second], number * 1000);
  }
  assert.equal(state.history.length, SUGGESTION_HISTORY_LIMIT);
  assert.equal(state.history[0].generationId, "suggestion-16");
  assert.equal(state.history.at(-1).generationId, "suggestion-7");
  assert.equal(state.displayed.generationId, "suggestion-17");

  state = newSuggestionSession("session-b");
  assert.equal(state.current, null);
  assert.equal(state.displayed, null);
  assert.equal(state.history.length, 0);
  assert.equal(suggestionStarted(state, session, "suggestion-18"), state);
  state = suggestionStarted(state, "session-b", "suggestion-1");
  assert.equal(state.current.status, "pending");

  class FakeSocket {
    static OPEN = 1;
    static sockets = [];
    readyState = 1;
    listeners = new Map();
    constructor() { FakeSocket.sockets.push(this); }
    addEventListener(type, listener) { this.listeners.set(type, listener); }
    send() {}
    close() { this.readyState = 3; }
    emit(type, data) { this.listeners.get(type)?.({ data: JSON.stringify(data) }); }
  }
  globalThis.WebSocket = FakeSocket;
  globalThis.window = globalThis;
  const callbacks = {
    onLevel() {}, onState() {}, onError() {}, onSpeechState() {}, onTranscript() {},
    onTranscriptionError() {}, onContext() {}, onContextError() {},
    onSuggestionStarted(sessionId, id) { state = suggestionStarted(state, sessionId, id); },
    onSuggestions(sessionId, id, cards) {
      state = suggestionCompleted(state, sessionId, id, cards, 9000);
    },
    onSuggestionError(sessionId, id) { state = suggestionFailed(state, sessionId, id); },
  };
  const transport = new AudioTransport("microphone", callbacks);
  const started = transport.start("ws://unused", { meetingSessionId: "session-b", activeSkillIds: [] });
  const oldSocket = FakeSocket.sockets.at(-1);
  oldSocket.emit("open");
  oldSocket.emit("message", { type: "audio.status", source: "microphone", status: "streaming" });
  await started;
  oldSocket.emit("message", { type: "suggestion.started", generation_id: "suggestion-1" });
  oldSocket.emit("message", { type: "suggestion.updated", generation_id: "suggestion-1", suggestions: [first] });
  oldSocket.emit("message", { type: "suggestion.updated", generation_id: "suggestion-1", suggestions: [first] });
  assert.equal(state.history.length, 0);
  assert.equal(state.displayed.generationId, "suggestion-1");
  transport.stop(false);
  const restarted = transport.start("ws://unused", { meetingSessionId: "session-b", activeSkillIds: [] });
  const newSocket = FakeSocket.sockets.at(-1);
  newSocket.emit("open");
  newSocket.emit("message", { type: "audio.status", source: "microphone", status: "streaming" });
  await restarted;
  newSocket.emit("message", { type: "suggestion.started", generation_id: "suggestion-1" });
  newSocket.emit("message", { type: "suggestion.updated", generation_id: "suggestion-1", suggestions: [first] });
  oldSocket.emit("message", { type: "suggestion.started", generation_id: "suggestion-2" });
  assert.equal(state.history.length, 0);
  assert.equal(state.current.generationId, "suggestion-1");
  transport.stop(false);
  console.log("Suggestion lifecycle verified.");
} finally {
  await server.close();
}
