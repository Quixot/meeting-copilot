from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI(title="Meeting Copilot Backend")


@app.get("/health")
async def health() -> dict[str, str]:
    """Return the service health for local connectivity checks."""
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Provide a minimal WebSocket exchange for desktop connectivity checks."""
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive_text()
            if message == "ping":
                await websocket.send_text("pong")
            else:
                await websocket.send_text(f"echo: {message}")
    except WebSocketDisconnect:
        pass

