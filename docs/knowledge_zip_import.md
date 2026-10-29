# Knowledge Base ZIP batch import

`POST /api/knowledge/import-zip` accepts one multipart `file` containing a `.zip` archive. The ZIP is a transport container, not a Knowledge Base document. Each safe `.txt`, `.md`, `.pdf`, or `.docx` entry is passed sequentially to the existing document ingestion service, including its extraction, chunking, E5 embedding, vector-space check, content SHA-256 duplicate rule, and original-file storage. Extension matching is case-insensitive. Nested ZIPs, directories, hidden OS metadata, and unsupported files are skipped.

The visible document filename retains the archive-relative path, for example `library/asyncio.txt`. Every imported chunk also stores `archive_name` and `archive_path` in its existing JSON metadata. Normal uploads keep their previous filename and metadata behavior. Identical content is still one document globally: a ZIP entry matching a normal upload or another entry is reported as `duplicate`, even when its path differs. No database migration is needed.

The result contains `total_entries`, `supported_entries`, `imported`, `skipped`, `duplicates`, `failed`, and an ordered entry result for every archive member. A malformed supported document can fail while later entries still import. Failed and skipped paths and short reasons are visible in the desktop summary; Python tracebacks are not returned. Archive-level errors such as an invalid ZIP return 400, while archive-size, entry-count, or advertised total-size violations return 413. The desktop accepts ZIPs alongside ordinary multi-file selections and refreshes the document list once after the selection finishes. It shows `Importing archive…` during the request; this first version does not stream per-entry progress or add a job queue.

## Safety limits

| Limit | Default | Environment override |
| --- | ---: | --- |
| Uploaded ZIP bytes | 200 MiB | `KB_ZIP_MAX_UPLOAD_BYTES` |
| Archive members | 10,000 | `KB_ZIP_MAX_ENTRIES` |
| Uncompressed bytes per entry | 20 MiB | `KB_ZIP_MAX_ENTRY_BYTES` |
| Total uncompressed bytes | 500 MiB | `KB_ZIP_MAX_TOTAL_BYTES` |
| Per-entry compression ratio | 200:1 | `KB_ZIP_MAX_COMPRESSION_RATIO` |

The per-entry limit also matches the ordinary document upload limit. Upload bytes are copied in 1 MiB blocks to a controlled spooled temporary file, and entries are read one at a time with a byte cap; the archive is never extracted into a directory. Paths with `..`, absolute/UNC paths, Windows drive prefixes, control characters, or excessive length are skipped. Symlink and Unix special-file entries are skipped, and encrypted entries are not opened. The temporary archive file is closed after the request. The ordinary ingested original files remain in the configured KB storage directory under generated UUID names, exactly as for single uploads.

## Usage

Select a `.zip` file in the desktop Knowledge Base upload control and click **Upload**, or use the backend directly:

```bash
curl -F 'file=@docs-test.zip;type=application/zip' \
  http://127.0.0.1:8765/api/knowledge/import-zip
```

On the isolated `meeting_copilot_test` database, a controlled `docs-test.zip` with `a.txt`, `nested/b.txt`, and `ignored.bin` produced **3 entries, 2 supported, 2 imported, 1 skipped, 0 duplicates, 0 failed** in 9.63 seconds including first local E5 model load. It created 2 documents and 2 chunks; raw KB Search returned both, and the synthetic documents and stored originals were cleaned afterward. No larger Python documentation ZIP was found locally for this run. The smoke did not change embedding, relevance, or search thresholds.
