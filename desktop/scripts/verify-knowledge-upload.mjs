import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import ts from "typescript";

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
    assert.deepEqual(result, { uploaded: names.length, failures: [] });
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
  assert.deepEqual(result.failures.map((failure) => failure.filename), ["first.pdf", "second.txt"]);
  assert.deepEqual(events, [
    "upload:first.pdf", "upload:second.txt", "upload:last.md", "refresh", "reset",
  ]);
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
console.log("Knowledge Base batch upload verified.");
