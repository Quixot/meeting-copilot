import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import ts from "typescript";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const source = readFileSync(new URL("../src/knowledgeUpload.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
}).outputText;
const { uploadKnowledgeFiles } = await import(
  `data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`
);

async function verifyPartialSuccessAndOrder() {
  const files = ["a.pdf", "b.txt", "duplicate.pdf", "bad.docx", "notes.md"].map((name) => ({ name }));
  const events = [];
  const result = await uploadKnowledgeFiles(files, {
    upload: async (file) => {
      events.push(`upload:${file.name}`);
      if (file.name === "duplicate.pdf") throw new Error("Document already exists.");
      if (file.name === "bad.docx") return { status: "failed", error_message: "Could not extract text." };
      return { status: "ready" };
    },
    onProgress: (current, total) => events.push(`progress:${current}/${total}`),
    refresh: async () => events.push("refresh"),
    resetInput: () => events.push("reset"),
  });

  assert.deepEqual(result, {
    uploaded: 3,
    duplicates: 0,
    skipped: 0,
    failed: 2,
    failures: [
      { filename: "duplicate.pdf", message: "Document already exists." },
      { filename: "bad.docx", message: "Could not extract text." },
    ],
  });
  assert.deepEqual(events, [
    "progress:1/5", "upload:a.pdf",
    "progress:2/5", "upload:b.txt",
    "progress:3/5", "upload:duplicate.pdf",
    "progress:4/5", "upload:bad.docx",
    "progress:5/5", "upload:notes.md",
    "refresh", "reset",
  ]);
}

async function verifySingleAndEmptySelections() {
  for (const names of [["one.pdf"], []]) {
    const events = [];
    const result = await uploadKnowledgeFiles(names.map((name) => ({ name })), {
      upload: async (file) => { events.push(`upload:${file.name}`); return { status: "ready" }; },
      onProgress: (current, total) => events.push(`progress:${current}/${total}`),
      refresh: async () => events.push("refresh"),
      resetInput: () => events.push("reset"),
    });
    assert.deepEqual(result, { uploaded: names.length, duplicates: 0, skipped: 0, failed: 0, failures: [] });
    assert.deepEqual(
      events,
      names.length ? ["progress:1/1", "upload:one.pdf", "refresh", "reset"] : ["reset"],
    );
  }
}

async function verifySeveralRequestFailuresDoNotStopTheBatch() {
  const events = [];
  const result = await uploadKnowledgeFiles(
    ["first.pdf", "second.txt", "last.md"].map((name) => ({ name })),
    {
      upload: async (file) => {
        events.push(`upload:${file.name}`);
        if (file.name !== "last.md") throw new Error(`Rejected ${file.name}`);
        return { status: "ready" };
      },
      onProgress: () => {},
      refresh: async () => events.push("refresh"),
      resetInput: () => events.push("reset"),
    },
  );
  assert.equal(result.uploaded, 1);
  assert.equal(result.failed, 2);
  assert.deepEqual(result.failures.map((failure) => failure.filename), ["first.pdf", "second.txt"]);
  assert.deepEqual(events, [
    "upload:first.pdf", "upload:second.txt", "upload:last.md", "refresh", "reset",
  ]);
}

async function verifyZipAndOrdinaryFilesShareOneRefresh() {
  const events = [];
  const files = ["ordinary.txt", "docs.ZIP", "later.md"].map((name) => ({ name }));
  const result = await uploadKnowledgeFiles(files, {
    upload: async (file) => { events.push(`document:${file.name}`); return { status: "ready" }; },
    importZip: async (file) => {
      events.push(`archive:${file.name}`);
      return {
        archive_name: file.name, total_entries: 5, supported_entries: 4,
        imported: 2, duplicates: 1, skipped: 1, failed: 1,
        entries: [
          { path: "a.txt", status: "imported", document_id: "a", error: null },
          { path: "nested/b.txt", status: "imported", document_id: "b", error: null },
          { path: "copy.txt", status: "duplicate", document_id: null, error: null },
          { path: "ignored.bin", status: "skipped", document_id: null, error: "Unsupported file type." },
          { path: "bad.docx", status: "failed", document_id: null, error: "Could not parse document." },
        ],
      };
    },
    onProgress: (current, total) => events.push(`progress:${current}/${total}`),
    refresh: async () => events.push("refresh"),
    resetInput: () => events.push("reset"),
  });
  assert.deepEqual(result, {
    uploaded: 4, duplicates: 1, skipped: 1, failed: 1,
    failures: [
      { filename: "docs.ZIP: ignored.bin", message: "Unsupported file type." },
      { filename: "docs.ZIP: bad.docx", message: "Could not parse document." },
    ],
  });
  assert.deepEqual(events, [
    "progress:1/3", "document:ordinary.txt", "progress:2/3", "archive:docs.ZIP",
    "progress:3/3", "document:later.md", "refresh", "reset",
  ]);
}

async function verifyArchiveFailureDoesNotBreakNextSelection() {
  const events = [];
  const result = await uploadKnowledgeFiles(
    [{ name: "bad.zip" }, { name: "good.txt" }],
    {
      upload: async () => { events.push("document"); return { status: "ready" }; },
      importZip: async () => { events.push("archive"); throw new Error("Invalid ZIP archive."); },
      onProgress: () => {},
      refresh: async () => events.push("refresh"),
      resetInput: () => events.push("reset"),
    },
  );
  assert.equal(result.uploaded, 1);
  assert.equal(result.failed, 1);
  assert.deepEqual(result.failures, [{ filename: "bad.zip", message: "Invalid ZIP archive." }]);
  assert.deepEqual(events, ["archive", "document", "refresh", "reset"]);
}

async function verifyResetAfterRefreshFailure() {
  const events = [];
  await assert.rejects(
    uploadKnowledgeFiles([{ name: "one.pdf" }], {
      upload: async () => { events.push("upload"); return { status: "ready" }; },
      onProgress: () => events.push("progress"),
      refresh: async () => { events.push("refresh"); throw new Error("List unavailable."); },
      resetInput: () => events.push("reset"),
    }),
    /List unavailable/,
  );
  assert.deepEqual(events, ["progress", "upload", "refresh", "reset"]);
}

await verifyPartialSuccessAndOrder();
await verifySingleAndEmptySelections();
await verifySeveralRequestFailuresDoNotStopTheBatch();
await verifyResetAfterRefreshFailure();
await verifyZipAndOrdinaryFilesShareOneRefresh();
await verifyArchiveFailureDoesNotBreakNextSelection();
const server = await createServer({ server: { middlewareMode: true }, appType: "custom" });
try {
  const { KnowledgeBaseView, KnowledgeUploadFeedback } = await server.ssrLoadModule("/src/KnowledgeBaseView.tsx");
  const { knowledgeApi } = await server.ssrLoadModule("/src/knowledgeApi.ts");
  const view = renderToStaticMarkup(React.createElement(KnowledgeBaseView));
  assert.match(view, /\.zip/);
  assert.match(view, /Add Documents or ZIP Archive/);
  const importing = renderToStaticMarkup(React.createElement(KnowledgeUploadFeedback, {
    progress: { current: 1, total: 2, filename: "docs.zip", isArchive: true },
  }));
  assert.match(importing, /Importing archive docs.zip \(1 of 2\)/);
  const uploading = renderToStaticMarkup(React.createElement(KnowledgeUploadFeedback, {
    progress: { current: 2, total: 2, filename: "ordinary.txt", isArchive: false },
  }));
  assert.match(uploading, /Uploading file ordinary.txt \(2 of 2\)/);
  const summary = renderToStaticMarkup(React.createElement(KnowledgeUploadFeedback, {
    summary: {
      uploaded: 2, duplicates: 1, skipped: 1, failed: 1,
      failures: [
        { filename: "docs.zip: ignored.bin", message: "Unsupported file type." },
        { filename: "docs.zip: bad.docx", message: "Could not parse document." },
      ],
    },
  }));
  assert.match(summary, /Imported 2 · Duplicates 1 · Skipped 1 · Failed 1/);
  assert.match(summary, /docs.zip: ignored.bin/);
  assert.match(summary, /docs.zip: bad.docx/);
  const originalFetch = globalThis.fetch;
  const requests = [];
  globalThis.fetch = async (url, options) => {
    requests.push({ url, options });
    return { ok: true, status: 200, json: async () => ({ imported: 2 }) };
  };
  try {
    const archive = new File(["zip bytes"], "docs.zip", { type: "application/zip" });
    assert.equal((await knowledgeApi.importZip(archive)).imported, 2);
    assert.match(requests[0].url, /\/api\/knowledge\/import-zip$/);
    assert.equal(requests[0].options.method, "POST");
    assert.equal(requests[0].options.body.get("file").name, "docs.zip");
    await knowledgeApi.uploadDocument(new File(["ordinary"], "normal.txt", { type: "text/plain" }));
    assert.match(requests[1].url, /\/api\/knowledge\/documents$/);
  } finally {
    globalThis.fetch = originalFetch;
  }
} finally {
  await server.close();
}
console.log("Knowledge Base batch upload verified.");
