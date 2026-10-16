import type { MeetingArtifact } from "./audioTransport";

export type ArtifactLifecycle = {
  sessionId: string | null;
  status: "idle" | "generating" | "ready" | "failed";
  artifact: MeetingArtifact | null;
};

export function newArtifactSession(sessionId: string | null): ArtifactLifecycle {
  return { sessionId, status: "idle", artifact: null };
}

export function artifactStarted(state: ArtifactLifecycle, sessionId: string): ArtifactLifecycle {
  if (sessionId !== state.sessionId || state.status !== "idle") return state;
  return { ...state, status: "generating" };
}

export function artifactUpdated(
  state: ArtifactLifecycle, sessionId: string, artifact: MeetingArtifact,
): ArtifactLifecycle {
  if (sessionId !== state.sessionId || state.status !== "generating") return state;
  return { ...state, status: "ready", artifact };
}

export function artifactFailed(state: ArtifactLifecycle, sessionId: string): ArtifactLifecycle {
  if (sessionId !== state.sessionId || state.status !== "generating") return state;
  return { ...state, status: "failed" };
}
