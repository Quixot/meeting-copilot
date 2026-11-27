import { backendHttpUrl } from "./backendUrl";

export type KnowledgeDocument = {
  id: string;
  filename: string;
  media_type: string;
  size_bytes: number;
  status: "processing" | "ready" | "failed";
  created_at: string;
  error_message: string | null;
};

export type KnowledgeSearchResult = {
  document_id: string;
  filename: string;
  chunk_id: string;
  chunk_index: number;
  page_number: number | null;
  section: string | null;
  text: string;
  similarity: number;
};

export type ZipImportResult = {
  archive_name: string;
  total_entries: number;
  supported_entries: number;
  imported: number;
  skipped: number;
  duplicates: number;
  failed: number;
  entries: {
    path: string;
    status: "imported" | "skipped" | "duplicate" | "failed";
    document_id: string | null;
    error: string | null;
  }[];
};

export type DeleteAllDocumentsResult = { deleted: number };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${backendHttpUrl}${path}`, init);
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(payload?.detail ?? "The backend request failed.");
  }
  return response.status === 204 ? (undefined as T) : ((await response.json()) as T);
}

export const knowledgeApi = {
  listDocuments: () => request<KnowledgeDocument[]>("/api/knowledge/documents"),
  uploadDocument: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<KnowledgeDocument>("/api/knowledge/documents", { method: "POST", body: formData });
  },
  importZip: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<ZipImportResult>("/api/knowledge/import-zip", { method: "POST", body: formData });
  },
  search: (query: string, limit = 5) =>
    request<KnowledgeSearchResult[]>("/api/knowledge/search", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query, limit }),
    }),
  deleteDocument: (id: string) =>
    request<void>(`/api/knowledge/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  deleteAllDocuments: (token: string, expectedCount: number, confirmation: "DELETE ALL") =>
    request<DeleteAllDocumentsResult>("/api/knowledge/documents/delete-all", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${token}` },
      body: JSON.stringify({ confirmation, expected_count: expectedCount }),
    }),
};
