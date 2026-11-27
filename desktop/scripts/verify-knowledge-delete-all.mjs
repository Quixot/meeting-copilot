import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const { KnowledgeBaseView, DeleteAllDocumentsPanel } = await server.ssrLoadModule("/src/KnowledgeBaseView.tsx");
  const { knowledgeApi } = await server.ssrLoadModule("/src/knowledgeApi.ts");
  const view = renderToStaticMarkup(React.createElement(KnowledgeBaseView));
  assert.match(view, /Documents \(0\)/);
  assert.match(view, /knowledge-danger-button[^>]*disabled=""[^>]*>Delete All/);

  const props = {
    count: 3, phrase: "", token: "", busy: false,
    onPhraseChange: () => {}, onTokenChange: () => {}, onCancel: () => {}, onConfirm: () => {},
  };
  const unconfirmed = renderToStaticMarkup(React.createElement(DeleteAllDocumentsPanel, props));
  assert.match(unconfirmed, /All 3 documents, their indexed content, embeddings, and stored originals will be permanently deleted/);
  assert.match(unconfirmed, /This cannot be undone/);
  assert.match(unconfirmed, /type="password"/);
  assert.match(unconfirmed, /knowledge-danger-button[^>]*disabled=""[^>]*>Permanently Delete All/);
  const confirmed = renderToStaticMarkup(React.createElement(DeleteAllDocumentsPanel, {
    ...props, phrase: "DELETE ALL", token: "private-token",
  }));
  assert.match(confirmed, /knowledge-danger-button[^>]*>Permanently Delete All/);
  assert.doesNotMatch(confirmed, /knowledge-danger-button[^>]*disabled=""/);
  const busy = renderToStaticMarkup(React.createElement(DeleteAllDocumentsPanel, {
    ...props, phrase: "DELETE ALL", token: "private-token", busy: true,
  }));
  assert.match(busy, /knowledge-danger-button[^>]*disabled=""[^>]*>Deleting/);

  const originalFetch = globalThis.fetch;
  const requests = [];
  globalThis.fetch = async (url, options) => {
    requests.push({ url, options });
    return { ok: true, status: 200, json: async () => ({ deleted: 3 }) };
  };
  try {
    assert.deepEqual(await knowledgeApi.deleteAllDocuments("private-token", 3, "DELETE ALL"), {
      deleted: 3,
    });
    assert.match(requests[0].url, /\/api\/knowledge\/documents\/delete-all$/);
    assert.equal(requests[0].options.method, "POST");
    assert.equal(requests[0].options.headers.authorization, "Bearer private-token");
    assert.deepEqual(JSON.parse(requests[0].options.body), {
      confirmation: "DELETE ALL", expected_count: 3,
    });
    globalThis.fetch = async () => ({
      ok: false, status: 409, json: async () => ({ detail: "Knowledge Base changed." }),
    });
    await assert.rejects(
      knowledgeApi.deleteAllDocuments("private-token", 3, "DELETE ALL"),
      /Knowledge Base changed/,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
} finally {
  await server.close();
}
console.log("Knowledge Base Delete All verified.");
