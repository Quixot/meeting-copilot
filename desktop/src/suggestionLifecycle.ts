import type { Suggestion } from "./audioTransport";

export const SUGGESTION_HISTORY_LIMIT = 10;

export type CompletedSuggestionGeneration = {
  generationId: string;
  suggestions: Suggestion[];
  completedAt: number;
};

export type SuggestionLifecycle = {
  sessionId: string | null;
  current: { generationId: string; status: "pending" | "completed" | "failed" } | null;
  displayed: CompletedSuggestionGeneration | null;
  history: CompletedSuggestionGeneration[];
  lastGeneration: number;
};

export function newSuggestionSession(sessionId: string | null): SuggestionLifecycle {
  return { sessionId, current: null, displayed: null, history: [], lastGeneration: 0 };
}

function generationNumber(generationId: string): number | null {
  const match = /^suggestion-([1-9]\d*)$/.exec(generationId);
  return match ? Number(match[1]) : null;
}

export function suggestionStarted(
  state: SuggestionLifecycle, sessionId: string, generationId: string,
): SuggestionLifecycle {
  if (sessionId !== state.sessionId) return state;
  const number = generationNumber(generationId);
  if (number === null || number <= state.lastGeneration) return state;
  return {
    ...state,
    current: { generationId, status: "pending" },
    lastGeneration: number,
  };
}

export function suggestionCompleted(
  state: SuggestionLifecycle, sessionId: string, generationId: string,
  suggestions: Suggestion[], completedAt: number,
): SuggestionLifecycle {
  if (sessionId !== state.sessionId
    || state.current?.generationId !== generationId
    || state.current.status !== "pending") return state;
  const history = state.displayed && state.displayed.suggestions.length > 0
    ? [state.displayed, ...state.history].slice(0, SUGGESTION_HISTORY_LIMIT)
    : state.history;
  return {
    ...state,
    current: { generationId, status: "completed" },
    displayed: { generationId, suggestions, completedAt },
    history,
  };
}

export function suggestionFailed(
  state: SuggestionLifecycle, sessionId: string, generationId: string,
): SuggestionLifecycle {
  if (sessionId !== state.sessionId
    || state.current?.generationId !== generationId
    || state.current.status !== "pending") return state;
  return { ...state, current: { generationId, status: "failed" } };
}
