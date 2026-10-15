import { FormEvent, useEffect, useRef, useState } from "react";

import {
  knowledgeApi,
  type KnowledgeDocument,
  type KnowledgeSearchResult,
} from "./knowledgeApi";
import { uploadKnowledgeFiles, type UploadBatchResult } from "./knowledgeUpload";

const supportedExtensions = [".pdf", ".docx", ".txt", ".md"];

export function KnowledgeBaseView() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<KnowledgeSearchResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<{ current: number; total: number }>();
  const [uploadSummary, setUploadSummary] = useState<UploadBatchResult>();
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string>();
  const fileInput = useRef<HTMLInputElement>(null);
  const uploadInProgress = useRef(false);

  const refreshDocuments = async () => {
    setLoading(true);
    try {
      setDocuments(await knowledgeApi.listDocuments());
    } catch (cause) {
      setError(message(cause, "Backend unavailable."));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => void refreshDocuments(), []);

  const upload = async () => {
    if (selectedFiles.length === 0 || uploadInProgress.current) return;
    uploadInProgress.current = true;
    setError(undefined);
    setUploadSummary(undefined);
    setUploading(true);
    try {
      const result = await uploadKnowledgeFiles(selectedFiles, {
        upload: knowledgeApi.uploadDocument,
        onProgress: (current, total) => setUploadProgress({ current, total }),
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

  return <section className="knowledge-base" aria-labelledby="knowledge-base-title">
    <h1 id="knowledge-base-title">Knowledge Base</h1>
    <p className="capture-error">{error}</p>
    <section><h2>Documents</h2>
      {loading ? <p className="capture-status">Loading documents…</p> : documents.length === 0 ? <p className="capture-status">No documents yet.</p> : <ul className="knowledge-list">{documents.map((document) => <li key={document.id}><span><strong>{document.filename}</strong><br />{document.status} · {formatSize(document.size_bytes)}{document.error_message ? ` · ${document.error_message}` : ""}</span><button onClick={() => void remove(document)} type="button">Remove</button></li>)}</ul>}
    </section>
    <section><h2>Add Document</h2><input accept={supportedExtensions.join(",")} disabled={uploading} multiple onChange={(event) => { setSelectedFiles(Array.from(event.target.files ?? [])); setUploadSummary(undefined); }} ref={fileInput} type="file" />
      {selectedFiles.length > 0 && <p className="capture-status">{selectedFiles.length === 1 ? `Selected: ${selectedFiles[0].name}` : `${selectedFiles.length} files selected`}</p>}
      <button disabled={selectedFiles.length === 0 || uploading} onClick={() => void upload()} type="button">{uploading ? "Uploading…" : "Upload"}</button>
      {uploadProgress && <p className="capture-status" role="status">Uploading {uploadProgress.current} of {uploadProgress.total}…</p>}
      {uploadSummary && <div className="capture-status" role="status"><p>{uploadSummary.uploaded} uploaded, {uploadSummary.failures.length} failed/skipped.</p>
        {uploadSummary.failures.length > 0 && <ul>{uploadSummary.failures.map((failure, index) => <li key={`${failure.filename}-${index}`}>{failure.filename}: {failure.message}</li>)}</ul>}
      </div>}
    </section>
    <section><h2>Search knowledge</h2><form onSubmit={(event) => void search(event)}><input aria-label="Search knowledge" onChange={(event) => setQuery(event.target.value)} value={query} /><button disabled={!query.trim() || searching} type="submit">{searching ? "Searching…" : "Search"}</button></form>
      {!searching && results.length === 0 && <p className="capture-status">No search results yet.</p>}
      <ol className="knowledge-results">{results.map((result) => <li key={result.chunk_id}><strong>{result.similarity.toFixed(2)} · {result.filename}</strong><br />{result.section && <span>{result.section}</span>}{result.page_number && <span> · Page {result.page_number}</span>}<p>{result.text}</p></li>)}</ol>
    </section>
  </section>;
}

function message(cause: unknown, fallback: string) { return cause instanceof Error ? cause.message : fallback; }
function formatSize(bytes: number) { return `${Math.max(1, Math.round(bytes / 1024))} KB`; }
