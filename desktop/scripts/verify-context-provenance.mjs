import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });

try {
  const { RelevantContext } = await server.ssrLoadModule("/src/RelevantContext.tsx");
  const { AudioTransport, parseContextUpdate } = await server.ssrLoadModule("/src/audioTransport.ts");
  const result = {
    document_id: "doc-9", filename: "ORION-09.txt", chunk_id: "chunk-9",
    chunk_index: 0, page_number: null, section: null, text: "Health context", similarity: 0.8,
  };
  const repair = {
    applied: true,
    raw_text: "What is the pecan health endpoint?",
    repaired_text: "What is the backend health endpoint?",
    changes: [{ from: "pecan", to: "backend", type: "text_edit" }],
    proposal_status: "accepted",
    query_source: "repaired_second_pass",
  };
  const render = (update, error) => renderToStaticMarkup(
    React.createElement(RelevantContext, { update, error }),
  );

  let current = parseContextUpdate({ results: [result] });
  let html = render(current);
  assert.match(html, /ORION-09.txt/);
  assert.doesNotMatch(html, /Adjusted for retrieval|Retrieval adjustment/);

  current = parseContextUpdate({ results: [result], transcript_repair: repair });
  html = render(current);
  assert.match(html, /aria-label="Retrieval adjustment"/);
  assert.match(html, /Adjusted for retrieval/);
  assert.match(html, /pecan.*backend/);
  assert.match(html, /Live transcript remains unchanged/);
  assert.doesNotMatch(html, /0\.9|confidence/);

  const twoChanges = {
    ...repair,
    changes: [
      { from: "pecan", to: "backend", type: "text_edit" },
      { from: "excess token", to: "access token", type: "text_edit" },
    ],
  };
  html = render(parseContextUpdate({ results: [result], transcript_repair: twoChanges }));
  assert.ok(html.indexOf("pecan") < html.indexOf("excess token"));
  assert.match(html, /excess token.*access token/);

  current = parseContextUpdate({ results: [result] });
  assert.doesNotMatch(render(current), /Adjusted for retrieval/);

  current = parseContextUpdate({ results: [], transcript_repair: repair });
  html = render(current);
  assert.match(html, /Adjusted for retrieval/);
  assert.match(html, /No relevant context yet/);

  current = parseContextUpdate({ results: [], transcript_repair: { ...repair, proposal_status: "policy_rejected" } });
  assert.doesNotMatch(render(current), /Adjusted for retrieval/);
  assert.doesNotMatch(render(parseContextUpdate({
    results: [result], transcript_repair: { ...repair, changes: [] },
  })), /Adjusted for retrieval/);
  assert.doesNotMatch(render(parseContextUpdate({ results: [result], transcript_repair: repair }), "Unavailable"), /Adjusted for retrieval/);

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
  const updates = [];
  const transcripts = [];
  const callbacks = {
    onLevel() {}, onState() {}, onError() {}, onSpeechState() {},
    onTranscript(entry) { transcripts.push(entry); },
    onTranscriptionError() {}, onContext(update) { updates.push(update); }, onContextError() {},
    onSuggestionStarted() {}, onSuggestions() {}, onSuggestionError() {},
  };
  const transport = new AudioTransport("microphone", callbacks);
  const started = transport.start("ws://unused", { meetingSessionId: "fresh-1", activeSkillIds: [] });
  const oldSocket = FakeSocket.sockets.at(-1);
  oldSocket.emit("open");
  oldSocket.emit("message", { type: "audio.status", source: "microphone", status: "streaming" });
  await started;
  oldSocket.emit("message", {
    type: "transcript.completed", source: "microphone", text: repair.raw_text,
    language: "en", transcription_ms: 100,
  });
  oldSocket.emit("message", { type: "context.updated", results: [result], transcript_repair: repair });
  assert.equal(updates.length, 1);
  assert.equal(transcripts.at(-1).text, repair.raw_text);
  transport.stop(false);
  const restarted = transport.start("ws://unused", { meetingSessionId: "fresh-2", activeSkillIds: [] });
  const newSocket = FakeSocket.sockets.at(-1);
  newSocket.emit("open");
  newSocket.emit("message", { type: "audio.status", source: "microphone", status: "streaming" });
  await restarted;
  newSocket.emit("message", { type: "context.updated", results: [result] });
  oldSocket.emit("message", { type: "context.updated", results: [result], transcript_repair: repair });
  assert.equal(updates.length, 2);
  assert.equal(updates.at(-1).transcriptRepair, undefined);
  transport.stop(false);
  console.log("Relevant Context repair provenance verified.");
} finally {
  await server.close();
}
