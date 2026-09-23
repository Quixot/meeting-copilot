import { useEffect, useState } from "react";

const backendWebSocketUrl =
  import.meta.env.VITE_BACKEND_WS_URL ?? "ws://127.0.0.1:8000/ws";

type ConnectionState = "connected" | "disconnected";

export function App() {
  const [connectionState, setConnectionState] =
    useState<ConnectionState>("disconnected");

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

  const isConnected = connectionState === "connected";

  return (
    <main className="app-shell">
      <section className="status-card" aria-live="polite">
        <p className="eyebrow">Desktop foundation</p>
        <h1>Meeting Copilot</h1>
        <p className={isConnected ? "status connected" : "status disconnected"}>
          <span aria-hidden="true" className="status-indicator" />
          Backend {connectionState}
        </p>
      </section>
    </main>
  );
}

