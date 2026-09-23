import { useEffect, useRef, useState } from "react";

import { AudioTransport } from "./audioTransport";
import { SystemAudioCapture } from "./systemAudioCapture";

const backendWebSocketUrl = import.meta.env.VITE_BACKEND_WS_URL ?? "ws://127.0.0.1:8000/ws";

type ConnectionState = "connected" | "disconnected";
type CaptureState = "not-capturing" | "capturing" | "error";
type TransportState = "not-streaming" | "streaming" | "error";

export function App() {
  const [connectionState, setConnectionState] = useState<ConnectionState>("disconnected");
  const [captureState, setCaptureState] = useState<CaptureState>("not-capturing");
  const [transportState, setTransportState] = useState<TransportState>("not-streaming");
  const [audioLevel, setAudioLevel] = useState(0);
  const [backendAudioLevel, setBackendAudioLevel] = useState(0);
  const [captureError, setCaptureError] = useState<string | undefined>();
  const [transportError, setTransportError] = useState<string | undefined>();
  const [isStartingCapture, setIsStartingCapture] = useState(false);
  const transportRef = useRef<AudioTransport | null>(null);
  const captureRef = useRef<SystemAudioCapture | null>(null);

  if (transportRef.current === null) {
    transportRef.current = new AudioTransport({
      onLevel: setBackendAudioLevel,
      onState: setTransportState,
      onError: (message) => {
        captureRef.current?.stop(false);
        setCaptureState("error");
        setTransportError(message);
      },
    });
  }
  if (captureRef.current === null) {
    captureRef.current = new SystemAudioCapture({
      onAudioFrame: (frame) => transportRef.current?.sendAudio(frame),
      onLevel: setAudioLevel,
      onStopped: () => {
        transportRef.current?.stop();
        setCaptureState("not-capturing");
      },
    });
  }

  useEffect(() => {
    let socket: WebSocket | undefined;
    let reconnectTimer: number | undefined;
    let disposed = false;
    const connect = () => {
      socket = new WebSocket(backendWebSocketUrl);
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
    const capture = captureRef.current;
    const transport = transportRef.current;
    return () => {
      capture?.stop(false);
      transport?.stop();
    };
  }, []);

  const startCapture = async () => {
    setCaptureError(undefined);
    setTransportError(undefined);
    setIsStartingCapture(true);
    try {
      await transportRef.current?.start(backendWebSocketUrl);
      await captureRef.current?.start();
      setCaptureState("capturing");
    } catch (error) {
      captureRef.current?.stop(false);
      transportRef.current?.stop();
      setCaptureState("error");
      setCaptureError(error instanceof Error ? error.message : "Unable to start system audio capture.");
    } finally {
      setIsStartingCapture(false);
    }
  };

  const stopCapture = () => {
    captureRef.current?.stop();
    transportRef.current?.stop();
    setCaptureState("not-capturing");
    setCaptureError(undefined);
    setTransportError(undefined);
  };

  const isConnected = connectionState === "connected";
  const isCapturing = captureState === "capturing";
  const meterPercent = Math.round(audioLevel * 100);
  const backendMeterPercent = Math.round(backendAudioLevel * 100);

  return (
    <main className="app-shell">
      <section className="status-card" aria-live="polite">
        <p className="eyebrow">Desktop foundation</p>
        <h1>Meeting Copilot</h1>
        <p className={isConnected ? "status connected" : "status disconnected"}>
          <span aria-hidden="true" className="status-indicator" />
          Backend {connectionState}
        </p>
        <section className="system-audio" aria-labelledby="system-audio-title">
          <h2 id="system-audio-title">System Audio</h2>
          <p className={isCapturing ? "capture-status capturing" : "capture-status"}>
            {captureState === "not-capturing" && "Not capturing"}
            {captureState === "capturing" && "Capturing"}
            {captureState === "error" && "Error"}
          </p>
          <AudioMeter label="System audio level" percent={meterPercent} />
          <div className="capture-actions">
            <button disabled={isCapturing || isStartingCapture} onClick={startCapture} type="button">
              {isStartingCapture ? "Starting…" : "Start Capture"}
            </button>
            <button disabled={!isCapturing} onClick={stopCapture} type="button">Stop Capture</button>
          </div>
          {captureError && <p className="capture-error">{captureError}</p>}
        </section>
        <section className="backend-audio" aria-labelledby="backend-audio-title">
          <h2 id="backend-audio-title">Backend audio</h2>
          <p className={transportState === "streaming" ? "capture-status capturing" : "capture-status"}>
            {transportState === "not-streaming" && "Not streaming"}
            {transportState === "streaming" && "Streaming"}
            {transportState === "error" && "Error"}
          </p>
          <AudioMeter label="Backend audio level" percent={backendMeterPercent} />
          {transportError && <p className="capture-error">{transportError}</p>}
        </section>
      </section>
    </main>
  );
}

function AudioMeter({ label, percent }: { label: string; percent: number }) {
  return (
    <div aria-label={`${label}: ${percent}%`} aria-valuemax={100} aria-valuemin={0} aria-valuenow={percent} className="audio-meter" role="progressbar">
      <div className="audio-meter-level" style={{ width: `${percent}%` }} />
    </div>
  );
}
