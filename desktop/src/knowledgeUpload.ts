export type UploadFailure = { filename: string; message: string };

export type UploadBatchResult = {
  uploaded: number;
  failures: UploadFailure[];
};

export async function uploadKnowledgeFiles<T extends { name: string }>(
  files: readonly T[],
  actions: {
    upload: (file: T) => Promise<{ status: string; error_message?: string | null }>;
    onProgress: (current: number, total: number) => void;
    refresh: () => Promise<void>;
    resetInput: () => void;
  },
): Promise<UploadBatchResult> {
  const result: UploadBatchResult = { uploaded: 0, failures: [] };
  try {
    for (const [index, file] of files.entries()) {
      actions.onProgress(index + 1, files.length);
      try {
        const document = await actions.upload(file);
        if (document.status === "failed") {
          result.failures.push({
            filename: file.name,
            message: document.error_message || "Document processing failed.",
          });
        } else {
          result.uploaded += 1;
        }
      } catch (cause) {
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
