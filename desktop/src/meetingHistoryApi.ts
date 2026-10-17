import { backendHttpUrl } from "./backendUrl";
import type { MeetingArtifact } from "./audioTransport";

export type MeetingSummary = {
  id: string;
  started_at: string;
  ended_at: string;
  title: string;
  artifact_status: "skipped" | "generating" | "ready" | "failed";
};

export type MeetingDetail = MeetingSummary & {
  transcript: {
    sequence: number;
    source: "microphone" | "system";
    text: string;
    started_at: string | null;
    ended_at: string | null;
  }[];
  artifact: MeetingArtifact | null;
};

export type MeetingSearchResult = MeetingSummary & { summary_preview: string | null };

/** Used by the History view so an older request cannot replace a newer query. */
export class LatestHistoryRequest {
  private generation = 0;
  next(): number { return ++this.generation; }
  isCurrent(generation: number): boolean { return generation === this.generation; }
  invalidate(): void { this.generation += 1; }
}

async function readJson<T>(path: string): Promise<T> {
  const response = await fetch(`${backendHttpUrl}${path}`);
  if (!response.ok) throw new Error(`Meeting History request failed (${response.status}).`);
  return response.json() as Promise<T>;
}

export function listMeetings(limit = 20, offset = 0): Promise<MeetingSummary[]> {
  return readJson(`/api/meetings?limit=${limit}&offset=${offset}`);
}

export function searchMeetings(query: string, limit = 20, offset = 0): Promise<MeetingSearchResult[]> {
  return readJson(`/api/meetings/search?q=${encodeURIComponent(query)}&limit=${limit}&offset=${offset}`);
}

export function loadMeetingRows(query: string): Promise<MeetingSummary[]> {
  return query.trim() ? searchMeetings(query.trim()) : listMeetings();
}

export function getMeeting(id: string): Promise<MeetingDetail> {
  return readJson(`/api/meetings/${encodeURIComponent(id)}`);
}
