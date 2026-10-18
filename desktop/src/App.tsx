import { useEffect, useRef, useState } from "react";

import {
  AudioTransport,
  type AudioSource,
  type AudioStartOptions,
  type ContextUpdate,
  type MeetingArtifact,
  type Suggestion,
  type TranscriptEntry,
} from "./audioTransport";
import { backendWebSocketUrl } from "./backendUrl";
import { KnowledgeBaseView } from "./KnowledgeBaseView";
import { freezeMeetingSkills, pruneSelectedSkillIds, type MeetingSkillSnapshot } from "./meetingSkills";
import { SkillsView } from "./SkillsView";
import type { SkillSummary } from "./skillsApi";
import { PcmAudioCapture } from "./systemAudioCapture";
import { RelevantContext } from "./RelevantContext";
import { SuggestionsPanel } from "./SuggestionsPanel";
import { MeetingArtifactPanel } from "./MeetingArtifactPanel";
import { MeetingHistoryView } from "./MeetingHistoryView";
import { ActionItemsView } from "./ActionItemsView";
import { artifactFailed, artifactStarted, artifactUpdated, newArtifactSession } from "./artifactLifecycle";
import {
  newSuggestionSession,
  suggestionCompleted,
  suggestionFailed,
  suggestionStarted,
} from "./suggestionLifecycle";


type ConnectionState = "connected" | "disconnected";
type CaptureState = "not-capturing" | "capturing" | "error";
type MicrophoneState = "not-capturing" | "capturing" | "permission-denied" | "error";
type TransportState = "not-streaming" | "streaming" | "error";

export function App() {
  const [view, setView] = useState<"meeting" | "history" | "actions" | "knowledge" | "skills">("meeting");
  const [historyTarget, setHistoryTarget] = useState<string | null>(null);
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);
  const [connectionState, setConnectionState] = useState<ConnectionState>("disconnected");
  const [systemState, setSystemState] = useState<CaptureState>("not-capturing");
  const [microphoneState, setMicrophoneState] = useState<MicrophoneState>("not-capturing");
  const [systemTransportState, setSystemTransportState] = useState<TransportState>("not-streaming");
  const [microphoneTransportState, setMicrophoneTransportState] = useState<TransportState>("not-streaming");
  const [systemLevel, setSystemLevel] = useState(0);
  const [backendSystemLevel, setBackendSystemLevel] = useState(0);
  const [backendMicrophoneLevel, setBackendMicrophoneLevel] = useState(0);
  const [systemSpeaking, setSystemSpeaking] = useState(false);
  const [microphoneSpeaking, setMicrophoneSpeaking] = useState(false);
  const [transcriptEntries, setTranscriptEntries] = useState<TranscriptEntry[]>([]);
  const [transcriptionError, setTranscriptionError] = useState<string | undefined>();
  const [contextUpdate, setContextUpdate] = useState<ContextUpdate>({ results: [] });
  const [contextError, setContextError] = useState<string | undefined>();
  const [suggestionLifecycle, setSuggestionLifecycle] = useState(newSuggestionSession(null));
  const [artifactLifecycle, setArtifactLifecycle] = useState(newArtifactSession(null));
  const [isSuggestionHistoryExpanded, setIsSuggestionHistoryExpanded] = useState(false);
  const [systemError, setSystemError] = useState<string | undefined>();
  const [microphoneError, setMicrophoneError] = useState<string | undefined>();
  const [isStartingSystem, setIsStartingSystem] = useState(false);
  const [isStartingMicrophone, setIsStartingMicrophone] = useState(false);
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [selectedSkillIds, setSelectedSkillIds] = useState<string[]>([]);
  const [meetingSkillSnapshot, setMeetingSkillSnapshot] = useState<MeetingSkillSnapshot | null>(null);
  const meetingSessionIdRef = useRef<string | null>(null);
  const meetingSkillSnapshotRef = useRef<MeetingSkillSnapshot | null>(null);
  const activeSourcesRef = useRef<Set<AudioSource>>(new Set());
  const pendingSourcesRef = useRef<Set<AudioSource>>(new Set());
  const systemTransportRef = useRef<AudioTransport | null>(null);
  const microphoneTransportRef = useRef<AudioTransport | null>(null);
  const systemCaptureRef = useRef<PcmAudioCapture | null>(null);
  const microphoneCaptureRef = useRef<PcmAudioCapture | null>(null);
  const releaseMeetingIfInactive = () => {
    if (activeSourcesRef.current.size > 0 || pendingSourcesRef.current.size > 0) return;
    meetingSessionIdRef.current = null;
    meetingSkillSnapshotRef.current = null;
    setMeetingSkillSnapshot(null);
    setSuggestionLifecycle(newSuggestionSession(null));
    setIsSuggestionHistoryExpanded(false);
  };

  const beginSource = (source: AudioSource): AudioStartOptions => {
    pendingSourcesRef.current.add(source);
    if (meetingSkillSnapshotRef.current === null) {
      setContextUpdate({ results: [] });
      setContextError(undefined);
      const snapshot = freezeMeetingSkills(selectedSkillIds, skills);
      meetingSessionIdRef.current = crypto.randomUUID();
      setSuggestionLifecycle(newSuggestionSession(meetingSessionIdRef.current));
      setArtifactLifecycle(newArtifactSession(meetingSessionIdRef.current));
      setIsSuggestionHistoryExpanded(false);
      meetingSkillSnapshotRef.current = snapshot;
      setMeetingSkillSnapshot(snapshot);
    }
    return {
      meetingSessionId: meetingSessionIdRef.current!,
      activeSkillIds: meetingSkillSnapshotRef.current.ids,
    };
  };

  const markSourceActive = (source: AudioSource) => {
    pendingSourcesRef.current.delete(source);
    activeSourcesRef.current.add(source);
  };

  const finishSource = (source: AudioSource) => {
    pendingSourcesRef.current.delete(source);
    activeSourcesRef.current.delete(source);
    releaseMeetingIfInactive();
  };

  const handleSuggestionStarted = (sessionId: string, generationId: string) => {
    if (sessionId !== meetingSessionIdRef.current) return;
    setSuggestionLifecycle((state) => suggestionStarted(state, sessionId, generationId));
  };

  const handleSuggestions = (sessionId: string, generationId: string, next: Suggestion[]) => {
    if (sessionId !== meetingSessionIdRef.current) return;
    setSuggestionLifecycle((state) => suggestionCompleted(
      state, sessionId, generationId, next, Date.now(),
    ));
  };

  const handleSuggestionError = (sessionId: string, generationId: string, _message: string) => {
    if (sessionId !== meetingSessionIdRef.current) return;
    setSuggestionLifecycle((state) => suggestionFailed(state, sessionId, generationId));
  };

  const handleArtifactStarted = (sessionId: string) => {
    setArtifactLifecycle((state) => artifactStarted(state, sessionId));
  };

  const handleArtifactUpdated = (sessionId: string, artifact: MeetingArtifact) => {
    setArtifactLifecycle((state) => artifactUpdated(state, sessionId, artifact));
  };

  const handleArtifactError = (sessionId: string, _message: string) => {
    setArtifactLifecycle((state) => artifactFailed(state, sessionId));
  };

  const handleContext = (update: ContextUpdate) => {
    setContextUpdate(update);
    setContextError(undefined);
  };

  const handleContextError = (message: string) => {
    setContextUpdate({ results: [] });
    setContextError(message);
  };

  if (systemTransportRef.current === null) {
    systemTransportRef.current = new AudioTransport("system", {
      onLevel: setBackendSystemLevel,
      onState: setSystemTransportState,
      onError: (message) => {
        systemCaptureRef.current?.stop(false);
        setSystemState("error");
        setSystemError(message);
        finishSource("system");
      },
      onSpeechState: setSystemSpeaking,
      onTranscript: (entry) => setTranscriptEntries((entries) => [...entries, entry]),
      onTranscriptionError: setTranscriptionError,
      onContext: handleContext,
      onContextError: handleContextError,
      onSuggestionStarted: handleSuggestionStarted,
      onSuggestions: handleSuggestions,
      onSuggestionError: handleSuggestionError,
      onArtifactStarted: handleArtifactStarted,
      onArtifactUpdated: handleArtifactUpdated,
      onArtifactError: handleArtifactError,
      onMeetingCompleted: () => setHistoryRefreshKey((value) => value + 1),
    });
  }
  if (microphoneTransportRef.current === null) {
    microphoneTransportRef.current = new AudioTransport("microphone", {
      onLevel: setBackendMicrophoneLevel,
      onState: setMicrophoneTransportState,
      onError: (message) => {
        microphoneCaptureRef.current?.stop(false);
        setMicrophoneState("error");
        setMicrophoneError(message);
        finishSource("microphone");
      },
      onSpeechState: setMicrophoneSpeaking,
      onTranscript: (entry) => setTranscriptEntries((entries) => [...entries, entry]),
      onTranscriptionError: setTranscriptionError,
      onContext: handleContext,
      onContextError: handleContextError,
      onSuggestionStarted: handleSuggestionStarted,
      onSuggestions: handleSuggestions,
      onSuggestionError: handleSuggestionError,
      onArtifactStarted: handleArtifactStarted,
      onArtifactUpdated: handleArtifactUpdated,
      onArtifactError: handleArtifactError,
      onMeetingCompleted: () => setHistoryRefreshKey((value) => value + 1),
    });
  }
  if (systemCaptureRef.current === null) {
    systemCaptureRef.current = new PcmAudioCapture(
      {
        onAudioFrame: (frame) => systemTransportRef.current?.sendAudio(frame),
        onLevel: setSystemLevel,
        onStopped: () => {
          systemTransportRef.current?.stop();
          finishSource("system");
          setSystemState("not-capturing");
        },
      },
      () => navigator.mediaDevices.getDisplayMedia({ audio: true, video: true }),
      "Windows system audio",
    );
  }
  if (microphoneCaptureRef.current === null) {
    microphoneCaptureRef.current = new PcmAudioCapture(
      {
        onAudioFrame: (frame) => microphoneTransportRef.current?.sendAudio(frame),
        onLevel: () => undefined,
        onStopped: () => {
          microphoneTransportRef.current?.stop();
          finishSource("microphone");
          setMicrophoneState("not-capturing");
        },
      },
      () => navigator.mediaDevices.getUserMedia({ audio: true, video: false }),
      "Windows microphone",
    );
  }

  useEffect(() => {
    let socket: WebSocket | undefined;
    let reconnectTimer: number | undefined;
    let disposed = false;
    const connect = () => {
      socket = new WebSocket(backendWebSocketUrl());
      socket.addEventListener("open", () => {
        setConnectionState("connected");
        socket?.send("ping");
      });
      socket.addEventListener("close", () => {
        setConnectionState("disconnected");
        if (!disposed) reconnectTimer = window.setTimeout(connect, 2_000);
      });
      socket.addEventListener("error", () => socket?.close());
    };
    connect();
    return () => {
      disposed = true;
      if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer);
      socket?.close();
    };
  }, []);

  useEffect(() => {
    const systemCapture = systemCaptureRef.current;
    const microphoneCapture = microphoneCaptureRef.current;
    const systemTransport = systemTransportRef.current;
    const microphoneTransport = microphoneTransportRef.current;
    return () => {
      systemCapture?.stop(false);
      microphoneCapture?.stop(false);
      systemTransport?.stop(false);
      microphoneTransport?.stop(false);
    };
  }, []);

  const startSystemCapture = async () => {
    setSystemError(undefined);
    setIsStartingSystem(true);
    const startOptions = beginSource("system");
    try {
      await systemTransportRef.current?.start(backendWebSocketUrl(), startOptions);
      await systemCaptureRef.current?.start();
      markSourceActive("system");
      setSystemState("capturing");
    } catch (error) {
      systemCaptureRef.current?.stop(false);
      systemTransportRef.current?.stop(false);
      finishSource("system");
      setSystemState("error");
      setSystemError(errorMessage(error, "Unable to start system audio capture."));
    } finally {
      setIsStartingSystem(false);
    }
  };

  const stopSystemCapture = () => {
    systemCaptureRef.current?.stop();
    systemTransportRef.current?.stop();
    finishSource("system");
    setSystemState("not-capturing");
    setSystemError(undefined);
  };

  const startMicrophoneCapture = async () => {
    setMicrophoneError(undefined);
    setIsStartingMicrophone(true);
    const startOptions = beginSource("microphone");
    try {
      await microphoneTransportRef.current?.start(backendWebSocketUrl(), startOptions);
      await microphoneCaptureRef.current?.start();
      markSourceActive("microphone");
      setMicrophoneState("capturing");
    } catch (error) {
      microphoneCaptureRef.current?.stop(false);
      microphoneTransportRef.current?.stop(false);
      finishSource("microphone");
      const permissionDenied = isPermissionDenied(error);
      setMicrophoneState(permissionDenied ? "permission-denied" : "error");
      setMicrophoneError(
        permissionDenied
          ? "Microphone permission was denied. Allow microphone access in Windows and try again."
          : errorMessage(error, "Unable to start microphone capture."),
      );
    } finally {
      setIsStartingMicrophone(false);
    }
  };

  const stopMicrophoneCapture = () => {
    microphoneCaptureRef.current?.stop();
    microphoneTransportRef.current?.stop();
    finishSource("microphone");
    setMicrophoneState("not-capturing");
    setMicrophoneError(undefined);
  };

  useEffect(() => {
    if (meetingSkillSnapshot === null) {
      setSelectedSkillIds((ids) => pruneSelectedSkillIds(ids, skills));
    }
  }, [meetingSkillSnapshot, skills]);

  const isConnected = connectionState === "connected";
  const isSystemCapturing = systemState === "capturing";
  const isMicrophoneCapturing = microphoneState === "capturing";

  return (
    <main className="app-shell">
      <nav className="app-nav" aria-label="Primary navigation">
        <button className={view === "meeting" ? "active" : ""} onClick={() => setView("meeting")} type="button">Meeting</button>
        <button className={view === "history" ? "active" : ""} onClick={() => { setHistoryTarget(null); setView("history"); }} type="button">Meeting History</button>
        <button className={view === "actions" ? "active" : ""} onClick={() => setView("actions")} type="button">Action Items</button>
        <button className={view === "knowledge" ? "active" : ""} onClick={() => setView("knowledge")} type="button">Knowledge Base</button>
        <button className={view === "skills" ? "active" : ""} onClick={() => setView("skills")} type="button">Skills</button>
      </nav>
      {view === "history" ? <MeetingHistoryView refreshKey={historyRefreshKey} openMeetingId={historyTarget} /> : view === "actions" ? <ActionItemsView refreshKey={historyRefreshKey} onOpenMeeting={(id) => { setHistoryTarget(id); setView("history"); }} /> : view === "knowledge" ? <KnowledgeBaseView /> : view === "skills" ? (
        <SkillsView
          meetingSkillSnapshot={meetingSkillSnapshot}
          onSelectedSkillIdsChanged={setSelectedSkillIds}
          onSkillsChanged={setSkills}
          selectedSkillIds={selectedSkillIds}
          skills={skills}
        />
      ) : <section className="status-card" aria-live="polite">
        <p className="eyebrow">Desktop foundation</p>
        <h1>Meeting Copilot</h1>
        <p className={isConnected ? "status connected" : "status disconnected"}>
          <span aria-hidden="true" className="status-indicator" />
          Backend {connectionState}
        </p>
        <section className="backend-audio" aria-labelledby="live-transcript-title">
          <h2 id="live-transcript-title">Live Transcript</h2>
          {transcriptionError && <p className="capture-error">{transcriptionError}</p>}
          {transcriptEntries.length === 0 ? <p className="capture-status">No transcript entries yet</p> : (
            <ol className="transcript-list">
              {transcriptEntries.map((entry, index) => <li key={index}><strong>{entry.source === "microphone" ? "Me" : "Others"}:</strong> {entry.text}</li>)}
            </ol>
          )}
        </section>
        <SuggestionsPanel
          historyExpanded={isSuggestionHistoryExpanded}
          lifecycle={suggestionLifecycle}
          onHistoryToggle={() => setIsSuggestionHistoryExpanded((expanded) => !expanded)}
          skills={meetingSkillSnapshot?.skills ?? []}
        />
        <MeetingArtifactPanel lifecycle={artifactLifecycle} />
        <RelevantContext error={contextError} update={contextUpdate} />
        <section className="system-audio" aria-labelledby="system-audio-title">
          <h2 id="system-audio-title">System Audio</h2>
          <CaptureStatus state={systemState} />
          <AudioMeter label="System audio level" level={systemLevel} />
          <div className="capture-actions">
            <button disabled={isSystemCapturing || isStartingSystem} onClick={startSystemCapture} type="button">
              {isStartingSystem ? "Starting…" : "Start Capture"}
            </button>
            <button disabled={!isSystemCapturing} onClick={stopSystemCapture} type="button">Stop Capture</button>
          </div>
          {systemError && <p className="capture-error">{systemError}</p>}
        </section>
        <section className="backend-audio" aria-labelledby="backend-system-title">
          <h2 id="backend-system-title">Backend / System</h2>
          <TransportStatus state={systemTransportState} />
          <AudioMeter label="Backend system audio level" level={backendSystemLevel} />
          <SpeechStatus source="System" speaking={systemSpeaking} />
        </section>
        <section className="backend-audio" aria-labelledby="microphone-title">
          <h2 id="microphone-title">Microphone</h2>
          <MicrophoneStatus state={microphoneState} />
          <div className="capture-actions">
            <button disabled={isMicrophoneCapturing || isStartingMicrophone} onClick={startMicrophoneCapture} type="button">
              {isStartingMicrophone ? "Starting…" : "Start Microphone"}
            </button>
            <button disabled={!isMicrophoneCapturing} onClick={stopMicrophoneCapture} type="button">Stop Microphone</button>
          </div>
          {microphoneError && <p className="capture-error">{microphoneError}</p>}
        </section>
        <section className="backend-audio" aria-labelledby="backend-microphone-title">
          <h2 id="backend-microphone-title">Backend / Microphone</h2>
          <TransportStatus state={microphoneTransportState} />
          <AudioMeter label="Backend microphone audio level" level={backendMicrophoneLevel} />
          <SpeechStatus source="Microphone" speaking={microphoneSpeaking} />
        </section>
      </section>}
    </main>
  );
}

function CaptureStatus({ state }: { state: CaptureState }) {
  return <p className={state === "capturing" ? "capture-status capturing" : "capture-status"}>{state === "capturing" ? "Capturing" : state === "error" ? "Error" : "Not capturing"}</p>;
}

function MicrophoneStatus({ state }: { state: MicrophoneState }) {
  const label = state === "capturing" ? "Capturing" : state === "permission-denied" ? "Permission denied" : state === "error" ? "Error" : "Not capturing";
  return <p className={state === "capturing" ? "capture-status capturing" : "capture-status"}>{label}</p>;
}

function TransportStatus({ state }: { state: TransportState }) {
  const label = state === "streaming" ? "Streaming" : state === "error" ? "Error" : "Not streaming";
  return <p className={state === "streaming" ? "capture-status capturing" : "capture-status"}>{label}</p>;
}

function AudioMeter({ label, level }: { label: string; level: number }) {
  const percent = Math.round(level * 100);
  return <div aria-label={`${label}: ${percent}%`} aria-valuemax={100} aria-valuemin={0} aria-valuenow={percent} className="audio-meter" role="progressbar"><div className="audio-meter-level" style={{ width: `${percent}%` }} /></div>;
}

function SpeechStatus({ source, speaking }: { source: string; speaking: boolean }) {
  return <p className={speaking ? "capture-status capturing" : "capture-status"}>{source}: {speaking ? "Speaking" : "Silent"}</p>;
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

function isPermissionDenied(error: unknown): boolean {
  return error instanceof DOMException && error.name === "NotAllowedError";
}
