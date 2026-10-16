export type AudioSource = "system" | "microphone";

export type TranscriptEntry = { source: AudioSource; text: string; language: string; transcriptionMs: number; };
export type ContextResult = { document_id: string; filename: string; chunk_id: string; chunk_index: number; page_number: number | null; section: string | null; text: string; similarity: number; };
export type TranscriptRepairProvenance = {
  applied: true;
  raw_text: string;
  repaired_text: string;
  changes: { from: string; to: string; type: string }[];
  proposal_status: "accepted";
  query_source: "repaired_second_pass";
};
export type ContextUpdate = { results: ContextResult[]; transcriptRepair?: TranscriptRepairProvenance };
export type SuggestionEvidence = {
  chunk_id: string;
  filename: string;
  section: string | null;
  page_number: number | null;
};
export type Suggestion = {
  id: string;
  kind: string;
  text: string;
  evidence_chunk_ids: string[];
  evidence?: SuggestionEvidence[];
};
export type MeetingArtifact = {
  summary: string;
  decisions: { text: string }[];
  action_items: { text: string; owner: string | null; due: string | null }[];
  unresolved_questions: { text: string }[];
};

export type AudioStartOptions = {
  meetingSessionId: string;
  activeSkillIds: readonly string[];
};

export type AudioTransportCallbacks = {
  onLevel: (level: number) => void;
  onState: (state: "not-streaming" | "streaming" | "error") => void;
  onError: (message: string) => void;
  onSpeechState: (speaking: boolean) => void;
  onTranscript: (entry: TranscriptEntry) => void;
  onTranscriptionError: (message: string) => void;
  onContext: (update: ContextUpdate) => void;
  onContextError: (message: string) => void;
  onSuggestionStarted: (sessionId: string, generationId: string) => void;
  onSuggestions: (sessionId: string, generationId: string, suggestions: Suggestion[]) => void;
  onSuggestionError: (sessionId: string, generationId: string, message: string) => void;
  onArtifactStarted: (sessionId: string) => void;
  onArtifactUpdated: (sessionId: string, artifact: MeetingArtifact) => void;
  onArtifactError: (sessionId: string, message: string) => void;
  onMeetingCompleted?: (sessionId: string) => void;
};

const streamFormat = { sample_rate: 16_000, channels: 1, sample_format: "s16le" };

/** Owns one source-tagged WebSocket that carries raw PCM frames to the backend. */
export class AudioTransport {
  private readonly callbacks: AudioTransportCallbacks;
  private readonly source: AudioSource;
  private socket: WebSocket | undefined;
  private startTimeout: number | undefined;
  private stopTimeout: number | undefined;
  private stopping = false;
  private meetingSessionId: string | null = null;

  constructor(source: AudioSource, callbacks: AudioTransportCallbacks) {
    this.source = source;
    this.callbacks = callbacks;
  }

  start(url: string, options: AudioStartOptions): Promise<void> {
    this.stop(false);
    this.meetingSessionId = options.meetingSessionId;
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(url);
      let startSettled = false;
      this.socket = socket;
      socket.binaryType = "arraybuffer";
      const failStart = (message: string) => {
        if (startSettled) return;
        startSettled = true;
        this.clearStartTimeout();
        this.callbacks.onState("error");
        this.callbacks.onError(message);
        reject(new Error(message));
      };
      const failActiveStream = (message: string) => {
        if (!startSettled) {
          failStart(message);
          socket.close();
          return;
        }
        this.socket = undefined;
        this.clearStartTimeout();
        this.callbacks.onState("error");
        this.callbacks.onError(message);
        socket.close();
      };

      socket.addEventListener("open", () => {
        if (socket !== this.socket) {
          socket.close();
          return;
        }
        socket.send(JSON.stringify({
          type: "audio.start",
          meeting_session_id: options.meetingSessionId,
          active_skill_ids: options.activeSkillIds,
          source: this.source,
          format: streamFormat,
        }));
        this.startTimeout = window.setTimeout(() => {
          failStart("The backend did not confirm the audio stream in time.");
          socket.close();
        }, 5_000);
      });
      socket.addEventListener("message", (event) => {
        if (socket !== this.socket) return;
        if (typeof event.data !== "string") return;
        let message: unknown;
        try {
          message = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!isRecord(message) || typeof message.type !== "string") return;
        if (this.stopping && (message.type.startsWith("suggestion.") || message.type.startsWith("context."))) return;
        if (message.session_id === options.meetingSessionId) {
          if (message.type === "meeting.artifact.started") {
            this.callbacks.onArtifactStarted(options.meetingSessionId);
            return;
          }
          if (message.type === "meeting.artifact.updated") {
            const artifact = parseMeetingArtifact(message.artifact);
            if (artifact) this.callbacks.onArtifactUpdated(options.meetingSessionId, artifact);
            return;
          }
          if (message.type === "meeting.artifact.error") {
            this.callbacks.onArtifactError(
              options.meetingSessionId,
              typeof message.message === "string" ? message.message : "Meeting summary is unavailable.",
            );
            return;
          }
          if (message.type === "audio.stop.completed") {
            if (message.meeting_completed === true) this.callbacks.onMeetingCompleted?.(options.meetingSessionId);
            this.stop(false);
            return;
          }
        }
        if (message.type === "audio.error") {
          failActiveStream(
            typeof message.message === "string"
              ? message.message
              : "The backend rejected the audio stream.",
          );
          return;
        }
        if (message.type === "suggestion.started" && typeof message.generation_id === "string") {
          this.callbacks.onSuggestionStarted(options.meetingSessionId, message.generation_id);
          return;
        }
        if (
          message.type === "suggestion.updated"
          && typeof message.generation_id === "string"
          && Array.isArray(message.suggestions)
        ) {
          this.callbacks.onSuggestions(
            options.meetingSessionId, message.generation_id, message.suggestions as Suggestion[],
          );
          return;
        }
        if (message.type === "suggestion.error" && typeof message.generation_id === "string") {
          this.callbacks.onSuggestionError(
            options.meetingSessionId,
            message.generation_id,
            typeof message.message === "string" ? message.message : "Suggestions are unavailable.",
          );
          return;
        }
        if (message.type === "context.updated" && Array.isArray(message.results)) {
          this.callbacks.onContext(parseContextUpdate(message));
          return;
        }
        if (message.type === "context.error") {
          const contextError = typeof message.message === "string" ? message.message : "Relevant context is unavailable.";
          console.info("Meeting context error:", contextError);
          this.callbacks.onContextError(contextError);
          return;
        }
        if (message.source !== this.source) return;
        if (message.type === "audio.status" && message.status === "streaming") {
          if (!startSettled) {
            startSettled = true;
            this.clearStartTimeout();
            this.callbacks.onState("streaming");
            resolve();
          }
          return;
        }
        if (message.type === "audio.level" && typeof message.level === "number") {
          this.callbacks.onLevel(Math.max(0, Math.min(1, message.level)));
          return;
        }
        if (message.type === "speech.started") {
          this.callbacks.onSpeechState(true);
          return;
        }
        if (message.type === "speech.ended") this.callbacks.onSpeechState(false);
        if (message.type === "transcript.completed" && typeof message.text === "string" && typeof message.language === "string" && typeof message.transcription_ms === "number") {
          this.callbacks.onTranscript({ source: this.source, text: message.text, language: message.language, transcriptionMs: message.transcription_ms });
          return;
        }
        if (message.type === "transcript.error") {
          this.callbacks.onTranscriptionError(typeof message.message === "string" ? message.message : "Transcription failed.");
        }
      });
      socket.addEventListener("error", () => failStart("Unable to connect the audio stream to the backend."));
      socket.addEventListener("close", () => {
        if (socket !== this.socket) return;
        this.socket = undefined;
        this.clearStartTimeout();
        this.clearStopTimeout();
        if (this.stopping) {
          this.stopping = false;
          this.callbacks.onArtifactError(options.meetingSessionId, "Meeting summary is unavailable.");
          return;
        }
        if (!startSettled) {
          failStart("The backend closed the audio stream before it started.");
          return;
        }
        this.callbacks.onLevel(0);
        this.callbacks.onSpeechState(false);
        this.callbacks.onState("error");
        this.callbacks.onError("The backend audio stream was disconnected.");
      });
    });
  }

  sendAudio(frame: ArrayBuffer): void {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(frame);
  }

  stop(graceful = true): void {
    this.clearStartTimeout();
    const socket = this.socket;
    if (graceful && socket?.readyState === WebSocket.OPEN) {
      if (!this.stopping) {
        this.stopping = true;
        socket.send(JSON.stringify({ type: "audio.stop" }));
        this.stopTimeout = window.setTimeout(() => {
          if (this.socket !== socket) return;
          if (this.meetingSessionId) {
            this.callbacks.onArtifactError(this.meetingSessionId, "Meeting summary is unavailable.");
          }
          this.stop(false);
        }, 120_000);
      }
    } else {
      this.socket = undefined;
      this.stopping = false;
      this.meetingSessionId = null;
      this.clearStopTimeout();
      socket?.close();
    }
    this.callbacks.onLevel(0);
    this.callbacks.onSpeechState(false);
    this.callbacks.onState("not-streaming");
  }

  private clearStartTimeout(): void {
    if (this.startTimeout !== undefined) {
      window.clearTimeout(this.startTimeout);
      this.startTimeout = undefined;
    }
  }

  private clearStopTimeout(): void {
    if (this.stopTimeout !== undefined) {
      window.clearTimeout(this.stopTimeout);
      this.stopTimeout = undefined;
    }
  }
}

function parseMeetingArtifact(value: unknown): MeetingArtifact | null {
  if (!isRecord(value) || typeof value.summary !== "string"
    || !Array.isArray(value.decisions) || !Array.isArray(value.action_items)
    || !Array.isArray(value.unresolved_questions)
    || !value.decisions.every((item) => isRecord(item) && typeof item.text === "string")
    || !value.unresolved_questions.every((item) => isRecord(item) && typeof item.text === "string")
    || !value.action_items.every((item) => isRecord(item) && typeof item.text === "string"
      && (item.owner === null || typeof item.owner === "string")
      && (item.due === null || typeof item.due === "string"))) return null;
  return value as MeetingArtifact;
}

export function parseContextUpdate(message: Record<string, unknown>): ContextUpdate {
  const results = message.results as ContextResult[];
  const repair = message.transcript_repair;
  if (!isRecord(repair)
    || repair.applied !== true
    || repair.proposal_status !== "accepted"
    || repair.query_source !== "repaired_second_pass"
    || typeof repair.raw_text !== "string"
    || typeof repair.repaired_text !== "string"
    || repair.raw_text === repair.repaired_text
    || !Array.isArray(repair.changes)
    || repair.changes.length === 0
    || !repair.changes.every((change) => isRecord(change)
      && typeof change.from === "string"
      && typeof change.to === "string"
      && typeof change.type === "string")) {
    return { results };
  }
  return { results, transcriptRepair: repair as TranscriptRepairProvenance };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
