import type { ZipImportResult } from "./knowledgeApi";

export type UploadFailure = { filename: string; message: string };

export type UploadBatchResult = {
  uploaded: number;
  duplicates: number;
  skipped: number;
  failed: number;
  failures: UploadFailure[];
};

export async function uploadKnowledgeFiles<T extends { name: string }>(
  files: readonly T[],
  actions: {
    upload: (file: T) => Promise<{ status: string; error_message?: string | null }>;
    importZip?: (file: T) => Promise<ZipImportResult>;
    onProgress: (current: number, total: number, file: T) => void;
    refresh: () => Promise<void>;
    resetInput: () => void;
  },
): Promise<UploadBatchResult> {
  const result: UploadBatchResult = { uploaded: 0, duplicates: 0, skipped: 0, failed: 0, failures: [] };
  try {
    for (const [index, file] of files.entries()) {
      actions.onProgress(index + 1, files.length, file);
      try {
        if (file.name.toLowerCase().endsWith(".zip") && actions.importZip) {
          const archive = await actions.importZip(file);
          result.uploaded += archive.imported;
          result.duplicates += archive.duplicates;
          result.skipped += archive.skipped;
          result.failed += archive.failed;
          for (const entry of archive.entries) {
            if (entry.status === "skipped" || entry.status === "failed") {
              result.failures.push({
                filename: `${file.name}: ${entry.path}`,
                message: entry.error || `${entry.status} entry`,
              });
            }
          }
          continue;
        }
        const document = await actions.upload(file);
        if (document.status === "failed") {
          result.failed += 1;
          result.failures.push({
            filename: file.name,
            message: document.error_message || "Document processing failed.",
          });
        } else {
          result.uploaded += 1;
        }
      } catch (cause) {
        result.failed += 1;
        result.failures.push({
          filename: file.name,
          message: cause instanceof Error ? cause.message : "Document upload failed.",
        });
      }
    }
    if (files.length > 0) await actions.refresh();
    return result;
  } finally {
    actions.resetInput();
  }
}
