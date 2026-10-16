import type { ContextUpdate, TranscriptRepairProvenance } from "./audioTransport";

export function RelevantContext({ update, error }: { update: ContextUpdate; error?: string }) {
  return (
    <section className="backend-audio" aria-labelledby="relevant-context-title">
      <h2 id="relevant-context-title">Relevant Context</h2>
      {!error && update.transcriptRepair && <RepairProvenance repair={update.transcriptRepair} />}
      {error ? <p className="capture-error">{error}</p> : update.results.length === 0
        ? <p className="capture-status">No relevant context yet</p>
        : <ol className="context-list">{update.results.map((result) => (
          <li key={result.chunk_id}>
            <strong>{result.filename}</strong>
            {result.section && <span> · {result.section}</span>}
            {result.page_number && <span> · Page {result.page_number}</span>}
            <p>{result.text}</p>
            <small>{result.similarity.toFixed(2)}</small>
          </li>
        ))}</ol>}
    </section>
  );
}

function RepairProvenance({ repair }: { repair: TranscriptRepairProvenance }) {
  return (
    <div className="context-repair" aria-label="Retrieval adjustment">
      <span className="context-repair-label">Adjusted for retrieval</span>
      <ul className="context-repair-changes">
        {repair.changes.map((change, index) => (
          <li key={index}>
            <span>{change.from || "(added)"}</span>
            <span aria-label="changed to" className="context-repair-arrow"> → </span>
            <span>{change.to || "(removed)"}</span>
          </li>
        ))}
      </ul>
      <small>Used for retrieval only. Live transcript remains unchanged.</small>
    </div>
  );
}
