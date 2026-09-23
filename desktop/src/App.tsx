import { useEffect, useRef, useState } from "react";

import { SystemAudioCapture } from "./systemAudioCapture";

const backendWebSocketUrl =
  import.meta.env.VITE_BACKEND_WS_URL ?? "ws://127.0.0.1:8000/ws";

type ConnectionState = "connected" | "disconnected";
type CaptureState = "not-capturing" | "capturing" | "error";

export function App() {
  const [connectionState, setConnectionState] =
    useState<ConnectionState>("disconnected");
  const [captureState, setCaptureState] =
    useState<CaptureState>("not-capturing");
  const [audioLevel, setAudioLevel] = useState(0);
  const [captureError, setCaptureError] = useState<string | undefined>();
  const [isStartingCapture, setIsStartingCapture] = useState(false);
  const captureRef = useRef<SystemAudioCapture | null>(null);

  if (captureRef.current === null) {
    captureRef.current = new SystemAudioCapture({
      onLevel: setAudioLevel,
      onStopped: () => setCaptureState("not-capturing"),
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
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2_000);
        }
      });

      socket.addEventListener("error", () => {
        socket?.close();
      });
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== undefined) {
        window.clearTimeout(reconnectTimer);
      }
      socket?.close();
    };
  }, []);

  useEffect(() => {
    const capture = captureRef.current;

    return () => {
      capture?.stop(false);
    };
  }, []);

  const startCapture = async () => {
    setCaptureError(undefined);
    setIsStartingCapture(true);

    try {
      await captureRef.current?.start();
      setCaptureState("capturing");
    } catch (error) {
      setCaptureState("error");
      setCaptureError(
        error instanceof Error ? error.message : "Unable to start system audio capture.",
      );
    } finally {
      setIsStartingCapture(false);
    }
  };

  const stopCapture = () => {
    captureRef.current?.stop();
    setCaptureState("not-capturing");
    setCaptureError(undefined);
  };

  const isConnected = connectionState === "connected";
  const isCapturing = captureState === "capturing";
  const meterPercent = Math.round(audioLevel * 100);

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
          <div
            aria-label={`System audio level: ${meterPercent}%`}
            aria-valuemax={100}
            aria-valuemin={0}
            aria-valuenow={meterPercent}
            className="audio-meter"
            role="progressbar"
          >
            <div className="audio-meter-level" style={{ width: `${meterPercent}%` }} />
          </div>
          <div className="capture-actions">
            <button disabled={isCapturing || isStartingCapture} onClick={startCapture} type="button">
              {isStartingCapture ? "Starting…" : "Start Capture"}
            </button>
            <button disabled={!isCapturing} onClick={stopCapture} type="button">
              Stop Capture
            </button>
          </div>
          {captureError && <p className="capture-error">{captureError}</p>}
        </section>
      </section>
    </main>
  );
}
