import type { Suggestion, SuggestionEvidence } from "./audioTransport";
import type { SkillSummary } from "./skillsApi";
import type { SuggestionLifecycle } from "./suggestionLifecycle";

export function SuggestionsPanel({
  lifecycle, skills, historyExpanded, onHistoryToggle,
}: {
  lifecycle: SuggestionLifecycle;
  skills: readonly Readonly<SkillSummary>[];
  historyExpanded: boolean;
  onHistoryToggle: () => void;
}) {
  const suggestions = lifecycle.displayed?.suggestions ?? [];
  return (
    <section className="backend-audio suggestions-panel" aria-labelledby="suggestions-title">
      <div className="suggestions-heading">
        <h2 id="suggestions-title">Suggestions</h2>
        <div className="suggestion-heading-status">
          <ActiveSkillIndicator skills={skills} />
          <SuggestionActivity active={lifecycle.current?.status === "pending"} />
        </div>
      </div>
      {lifecycle.current?.status === "failed" && (
        <p className="suggestion-error" role="status">Suggestions temporarily unavailable.</p>
      )}
      {suggestions.length === 0 ? (
        <p className="capture-status">No suggestion for this moment.</p>
      ) : (
        <ol className="suggestion-list">
          {suggestions.map((suggestion) => <SuggestionCard key={suggestion.id} suggestion={suggestion} />)}
        </ol>
      )}
      {lifecycle.history.length > 0 && (
        <div className="suggestion-history">
          <button
            aria-expanded={historyExpanded}
            className="history-toggle"
            onClick={onHistoryToggle}
            type="button"
          >
            History ({lifecycle.history.length}) {historyExpanded ? "▴" : "▾"}
          </button>
          {historyExpanded && (
            <ol className="suggestion-history-list">
              {lifecycle.history.map((entry) => (
                <li key={entry.generationId}>
                  <time dateTime={new Date(entry.completedAt).toISOString()}>
                    {new Date(entry.completedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                  </time>
                  <ol className="suggestion-list history-cards">
                    {entry.suggestions.map((suggestion) => (
                      <SuggestionCard key={suggestion.id} suggestion={suggestion} />
                    ))}
                  </ol>
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </section>
  );
}

function ActiveSkillIndicator({ skills }: { skills: readonly Readonly<SkillSummary>[] }) {
  if (skills.length === 0) return null;
  const names = skills.map((skill) => skill.name).join(", ");
  const label = skills.length + " active Skill" + (skills.length === 1 ? "" : "s") + ": " + names;
  return (
    <span aria-label={label} className="active-skill-indicator" title={label}>
      <span aria-hidden="true">S</span> {skills.length}
    </span>
  );
}

function SuggestionActivity({ active }: { active: boolean }) {
  return (
    <span
      aria-label={active ? "Generating suggestions" : undefined}
      className={active ? "suggestion-activity active" : "suggestion-activity"}
      role={active ? "status" : undefined}
      title={active ? "Generating suggestions" : undefined}
    >
      <span aria-hidden="true" />
      <span aria-hidden="true" />
      <span aria-hidden="true" />
    </span>
  );
}

function SuggestionCard({ suggestion }: { suggestion: Suggestion }) {
  return (
    <li className={`suggestion-card suggestion-${suggestion.kind}`}>
      <span className="suggestion-kind">{suggestion.kind.replaceAll("_", " ")}</span>
      <p>{suggestion.text}</p>
      {suggestion.evidence && suggestion.evidence.length > 0 && (
        suggestion.evidence.length === 1
          ? <p className="suggestion-evidence">Based on: {formatEvidence(suggestion.evidence[0])}</p>
          : <MultiSourceEvidence evidence={suggestion.evidence} />
      )}
    </li>
  );
}

function MultiSourceEvidence({ evidence }: { evidence: SuggestionEvidence[] }) {
  const totals = new Map<string, number>();
  for (const source of evidence) totals.set(source.filename, (totals.get(source.filename) ?? 0) + 1);
  const seen = new Map<string, number>();
  return (
    <div className="suggestion-evidence">
      <span>Sources:</span>
      <ul>
        {evidence.map((source) => {
          const passage = (seen.get(source.filename) ?? 0) + 1;
          seen.set(source.filename, passage);
          const total = totals.get(source.filename) ?? 1;
          return (
            <li key={source.chunk_id}>
              {formatEvidence(source)}{total > 1 ? ` · Passage ${passage} of ${total}` : ""}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function formatEvidence(evidence: SuggestionEvidence) {
  const details = [evidence.filename, evidence.section, evidence.page_number ? `Page ${evidence.page_number}` : undefined]
    .filter((value): value is string => Boolean(value));
  return details.join(" · ");
}
