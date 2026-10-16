import type { ArtifactLifecycle } from "./artifactLifecycle";

export function MeetingArtifactPanel({ lifecycle }: { lifecycle: ArtifactLifecycle }) {
  if (lifecycle.status === "idle") return null;
  const artifact = lifecycle.artifact;
  return (
    <section className="backend-audio meeting-artifact" aria-labelledby="meeting-summary-title">
      <h2 id="meeting-summary-title">Meeting Summary</h2>
      {lifecycle.status === "generating" && <p role="status">Generating meeting summary…</p>}
      {lifecycle.status === "failed" && <p role="status">Meeting summary is unavailable.</p>}
      {lifecycle.status === "ready" && artifact && (
        <>
          <h3>Summary</h3>
          <p>{artifact.summary}</p>
          {artifact.decisions.length > 0 && (
            <section aria-labelledby="meeting-decisions-title">
              <h3 id="meeting-decisions-title">Decisions</h3>
              <ul>{artifact.decisions.map((item, index) => <li key={index}>{item.text}</li>)}</ul>
            </section>
          )}
          {artifact.action_items.length > 0 && (
            <section aria-labelledby="meeting-actions-title">
              <h3 id="meeting-actions-title">Action Items</h3>
              <ul>{artifact.action_items.map((item, index) => (
                <li key={index}>
                  {item.text}
                  {item.owner && <span> — Owner: {item.owner}</span>}
                  {item.due && <span> — Due: {item.due}</span>}
                </li>
              ))}</ul>
            </section>
          )}
          {artifact.unresolved_questions.length > 0 && (
            <section aria-labelledby="meeting-questions-title">
              <h3 id="meeting-questions-title">Open Questions</h3>
              <ul>{artifact.unresolved_questions.map((item, index) => <li key={index}>{item.text}</li>)}</ul>
            </section>
          )}
        </>
      )}
    </section>
  );
}
