import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from meeting_copilot_backend.audio_ingestion import AudioIngestor

app = FastAPI(title="Meeting Copilot Backend")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    ingestor = AudioIngestor()
    is_streaming = False
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                is_streaming = await handle_control_message(
                    websocket, message["text"], ingestor, is_streaming
                )
                continue
            if "bytes" in message and message["bytes"] is not None:
                if not is_streaming:
                    await send_audio_error(websocket, "Audio frame received before audio.start.")
                    continue
                try:
                    level = ingestor.ingest(message["bytes"])
                except ValueError as error:
                    await send_audio_error(websocket, str(error))
                    continue
                await websocket.send_json(
                    {"type": "audio.level", "source": ingestor.source, "level": level}
                )
    except WebSocketDisconnect:
        pass
    finally:
        ingestor.stop()


async def handle_control_message(
    websocket: WebSocket,
    raw_message: str,
    ingestor: AudioIngestor,
    is_streaming: bool,
) -> bool:
    if raw_message == "ping":
        await websocket.send_text("pong")
        return is_streaming
    try:
        message = json.loads(raw_message)
    except json.JSONDecodeError:
        await websocket.send_text(f"echo: {raw_message}")
        return is_streaming
    if not isinstance(message, dict):
        await send_audio_error(websocket, "Control messages must be JSON objects.")
        return is_streaming
    if message.get("type") == "audio.start":
        try:
            ingestor.configure(message.get("source"), message.get("format"))
        except ValueError as error:
            await send_audio_error(websocket, str(error))
            return False
        await websocket.send_json(
            {"type": "audio.status", "source": ingestor.source, "status": "streaming"}
        )
        return True
    if message.get("type") == "audio.stop":
        source = ingestor.source
        ingestor.stop()
        await websocket.send_json(
            {"type": "audio.status", "source": source, "status": "not-streaming"}
        )
        return False
    await send_audio_error(websocket, "Unsupported control message.")
    return is_streaming


async def send_audio_error(websocket: WebSocket, message: str) -> None:
    await websocket.send_json({"type": "audio.error", "message": message})
