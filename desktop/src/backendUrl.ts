const defaultBackendHttpUrl = "http://127.0.0.1:8765";

export const backendHttpUrl = import.meta.env.VITE_BACKEND_HTTP_URL ?? defaultBackendHttpUrl;

export function backendWebSocketUrl(): string {
  const url = new URL(backendHttpUrl);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.pathname = "/ws";
  return url.toString();
}
