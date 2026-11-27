import { FormEvent, useEffect, useRef, useState } from "react";

import {
  knowledgeApi,
  type KnowledgeDocument,
  type KnowledgeSearchResult,
} from "./knowledgeApi";
import { uploadKnowledgeFiles, type UploadBatchResult } from "./knowledgeUpload";

const supportedExtensions = [".pdf", ".docx", ".txt", ".md", ".zip"];

export function KnowledgeBaseView() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<KnowledgeSearchResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<{ current: number; total: number; filename: string; isArchive: boolean }>();
  const [uploadSummary, setUploadSummary] = useState<UploadBatchResult>();
  const [searching, setSearching] = useState(false);
  const [deleteAllOpen, setDeleteAllOpen] = useState(false);
  const [deleteAllPhrase, setDeleteAllPhrase] = useState("");
  const [deleteAllToken, setDeleteAllToken] = useState("");
  const [deletingAll, setDeletingAll] = useState(false);
  const [deleteAllSuccess, setDeleteAllSuccess] = useState<string>();
  const [error, setError] = useState<string>();
  const fileInput = useRef<HTMLInputElement>(null);
  const uploadInProgress = useRef(false);
  const deleteAllInProgress = useRef(false);

  const refreshDocuments = async () => {
    setLoading(true);
    try {
      const currentDocuments = await knowledgeApi.listDocuments();
      setDocuments(currentDocuments);
      if (currentDocuments.length === 0) setResults([]);
    } catch (cause) {
      setError(message(cause, "Backend unavailable."));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => void refreshDocuments(), []);

  const upload = async () => {
    if (selectedFiles.length === 0 || uploadInProgress.current || deleteAllInProgress.current) return;
    uploadInProgress.current = true;
    setError(undefined);
    setDeleteAllSuccess(undefined);
    setUploadSummary(undefined);
    setUploading(true);
    try {
      const result = await uploadKnowledgeFiles(selectedFiles, {
        upload: knowledgeApi.uploadDocument,
        importZip: knowledgeApi.importZip,
        onProgress: (current, total, file) => setUploadProgress({
          current, total, filename: file.name, isArchive: file.name.toLowerCase().endsWith(".zip"),
        }),
        refresh: refreshDocuments,
        resetInput: () => {
          if (fileInput.current) fileInput.current.value = "";
          setSelectedFiles([]);
        },
      });
      setUploadSummary(result);
    } catch (cause) {
      setError(message(cause, "Could not finish the upload batch."));
    } finally {
      setUploadProgress(undefined);
      setUploading(false);
      uploadInProgress.current = false;
    }
  };

  const search = async (event: FormEvent) => {
    event.preventDefault();
    if (!query.trim()) return;
    setError(undefined);
    setSearching(true);
    try {
      setResults(await knowledgeApi.search(query.trim(), 5));
    } catch (cause) {
      setError(message(cause, "Search failed."));
    } finally {
      setSearching(false);
    }
  };

  const remove = async (document: KnowledgeDocument) => {
    if (!window.confirm(`Remove ${document.filename}?`)) return;
    setError(undefined);
    try {
      await knowledgeApi.deleteDocument(document.id);
      setDocuments((items) => items.filter((item) => item.id !== document.id));
      setResults((items) => items.filter((item) => item.document_id !== document.id));
    } catch (cause) {
      setError(message(cause, "Could not remove the document."));
    }
  };

  const deleteAll = async () => {
    if (deleteAllInProgress.current || uploadInProgress.current || uploading || deleteAllPhrase !== "DELETE ALL" || !deleteAllToken) return;
    deleteAllInProgress.current = true;
    setDeletingAll(true);
    setError(undefined);
    setDeleteAllSuccess(undefined);
    try {
      const result = await knowledgeApi.deleteAllDocuments(deleteAllToken, documents.length, "DELETE ALL");
      setDocuments([]);
      setResults([]);
      setDeleteAllSuccess(`Permanently deleted ${result.deleted} document${result.deleted === 1 ? "" : "s"} and indexed content.`);
    } catch (cause) {
      setError(message(cause, "Could not delete Knowledge Base documents."));
    } finally {
      setDeleteAllPhrase("");
      setDeleteAllToken("");
      setDeleteAllOpen(false);
      await refreshDocuments();
      setDeletingAll(false);
      deleteAllInProgress.current = false;
    }
  };

  return <section className="knowledge-base" aria-labelledby="knowledge-base-title">
    <h1 id="knowledge-base-title">Knowledge Base</h1>
    {error && <p className="capture-error" role="alert">{error}</p>}
    {deleteAllSuccess && <p className="capture-status" role="status">{deleteAllSuccess}</p>}
    <section><div className="knowledge-documents-heading"><h2>Documents ({documents.length})</h2><button className="knowledge-danger-button" disabled={loading || uploading || deletingAll || documents.length === 0} onClick={() => setDeleteAllOpen(true)} type="button">Delete All</button></div>
      {deleteAllOpen && <DeleteAllDocumentsPanel count={documents.length} phrase={deleteAllPhrase} token={deleteAllToken} busy={deletingAll} onPhraseChange={setDeleteAllPhrase} onTokenChange={setDeleteAllToken} onCancel={() => { setDeleteAllOpen(false); setDeleteAllPhrase(""); setDeleteAllToken(""); }} onConfirm={() => void deleteAll()} />}
      {loading ? <p className="capture-status">Loading documents…</p> : documents.length === 0 ? <p className="capture-status">No documents yet.</p> : <ul className="knowledge-list">{documents.map((document) => <li key={document.id}><span><strong>{document.filename}</strong><br />{document.status} · {formatSize(document.size_bytes)}{document.error_message ? ` · ${document.error_message}` : ""}</span><button disabled={deletingAll} onClick={() => void remove(document)} type="button">Remove</button></li>)}</ul>}
    </section>
    <section><h2>Add Documents or ZIP Archive</h2><input accept={supportedExtensions.join(",")} disabled={uploading || deletingAll} multiple onChange={(event) => { setSelectedFiles(Array.from(event.target.files ?? [])); setUploadSummary(undefined); }} ref={fileInput} type="file" />
      {selectedFiles.length > 0 && <p className="capture-status">Selected: {selectedFiles.map((file) => file.name).join(", ")}</p>}
      <button disabled={selectedFiles.length === 0 || uploading || deletingAll} onClick={() => void upload()} type="button">{uploading ? "Importing…" : "Upload"}</button>
      <KnowledgeUploadFeedback progress={uploadProgress} summary={uploadSummary} />
    </section>
    <section><h2>Search knowledge</h2><form onSubmit={(event) => void search(event)}><input aria-label="Search knowledge" onChange={(event) => setQuery(event.target.value)} value={query} /><button disabled={!query.trim() || searching} type="submit">{searching ? "Searching…" : "Search"}</button></form>
      {!searching && results.length === 0 && <p className="capture-status">No search results yet.</p>}
      <ol className="knowledge-results">{results.map((result) => <li key={result.chunk_id}><strong>{result.similarity.toFixed(2)} · {result.filename}</strong><br />{result.section && <span>{result.section}</span>}{result.page_number && <span> · Page {result.page_number}</span>}<p>{result.text}</p></li>)}</ol>
    </section>
  </section>;
}

function message(cause: unknown, fallback: string) { return cause instanceof Error ? cause.message : fallback; }
function formatSize(bytes: number) { return `${Math.max(1, Math.round(bytes / 1024))} KB`; }

export function DeleteAllDocumentsPanel({ count, phrase, token, busy, onPhraseChange, onTokenChange, onCancel, onConfirm }: {
  count: number;
  phrase: string;
  token: string;
  busy: boolean;
  onPhraseChange: (value: string) => void;
  onTokenChange: (value: string) => void;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  return <div className="knowledge-delete-confirmation" role="group" aria-label="Confirm Delete All">
    <p>All {count} documents, their indexed content, embeddings, and stored originals will be permanently deleted. This cannot be undone.</p>
    <label>Type DELETE ALL to confirm<input autoComplete="off" onChange={(event) => onPhraseChange(event.target.value)} value={phrase} /></label>
    <label>Deletion authorization token<input autoComplete="off" onChange={(event) => onTokenChange(event.target.value)} type="password" value={token} /></label>
    <small>Enter the private KB_DELETE_ALL_TOKEN configured for this backend.</small>
    <div className="knowledge-delete-actions"><button disabled={busy} onClick={onCancel} type="button">Cancel</button><button className="knowledge-danger-button" disabled={busy || count === 0 || phrase !== "DELETE ALL" || !token} onClick={onConfirm} type="button">{busy ? "Deleting…" : "Permanently Delete All"}</button></div>
  </div>;
}

export function KnowledgeUploadFeedback({ progress, summary }: {
  progress?: { current: number; total: number; filename: string; isArchive: boolean };
  summary?: UploadBatchResult;
}) {
  return <>
    {progress && <p className="capture-status" role="status">{progress.isArchive ? "Importing archive" : "Uploading file"} {progress.filename} ({progress.current} of {progress.total})…</p>}
    {summary && <div className="capture-status" role="status"><p>Imported {summary.uploaded} · Duplicates {summary.duplicates} · Skipped {summary.skipped} · Failed {summary.failed}</p>
      {summary.failures.length > 0 && <ul>{summary.failures.map((failure, index) => <li key={`${failure.filename}-${index}`}>{failure.filename}: {failure.message}</li>)}</ul>}
    </div>}
  </>;
}
