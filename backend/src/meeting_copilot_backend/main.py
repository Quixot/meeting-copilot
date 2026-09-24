import asyncio
import json
import logging

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from meeting_copilot_backend.audio_ingestion import AudioIngestor
from meeting_copilot_backend.context_retrieval import MeetingContextRetriever
from meeting_copilot_backend.embeddings import EmbeddingService, SentenceTransformerEmbedder
from meeting_copilot_backend.knowledge_database import get_session
from meeting_copilot_backend.knowledge_models import Document
from meeting_copilot_backend.knowledge_schemas import DocumentResponse, SearchRequest, SearchResult
from meeting_copilot_backend.knowledge_service import DocumentIngestionService
from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcription import FasterWhisperBackend, TranscriptionService

logger = logging.getLogger(__name__)
context_logger = logging.getLogger("meeting_copilot_backend.context")


def configure_development_logging() -> None:
    """Keep application diagnostics visible without logging WebSocket PCM frames."""

    application_logger = logging.getLogger("meeting_copilot_backend")
    application_logger.setLevel(logging.INFO)
    context_logger.setLevel(logging.INFO)
    context_logger.propagate = False
    context_logger.disabled = False
    if not any(
        getattr(handler, "_meeting_context_handler", False) for handler in context_logger.handlers
    ):
        handler = logging.StreamHandler()
        handler._meeting_context_handler = True
        handler.setFormatter(logging.Formatter("%(levelname)s: %(name)s: %(message)s"))
        context_logger.addHandler(handler)
    for name in (
        "uvicorn.protocols.websockets",
        "websockets",
        "websockets.client",
        "websockets.server",
    ):
        logging.getLogger(name).setLevel(logging.INFO)


configure_development_logging()
context_logger.info(
    "Meeting context diagnostics enabled effective_level=%s handlers=%s propagate=%s disabled=%s",
    context_logger.getEffectiveLevel(),
    len(context_logger.handlers),
    context_logger.propagate,
    context_logger.disabled,
)
transcription_service = TranscriptionService(FasterWhisperBackend())
embedding_service = EmbeddingService(SentenceTransformerEmbedder())
knowledge_service = DocumentIngestionService(embedding_service)
retrieval_service = RetrievalService(embedding_service)
meeting_sessions = MeetingSessionRegistry(retrieval_service)
app = FastAPI(title="Meeting Copilot Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["content-type"],
)


@app.post("/api/knowledge/documents", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...), session: AsyncSession = Depends(get_session)
) -> Document:
    if not file.filename:
        raise HTTPException(400, "A filename is required.")
    try:
        return await knowledge_service.ingest(
            file.filename, file.content_type or "", await file.read(), session
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/knowledge/search", response_model=list[SearchResult])
async def search_knowledge(request: SearchRequest, session: AsyncSession = Depends(get_session)):
    return await retrieval_service.search(request.query, request.limit, session)


@app.get("/api/knowledge/documents", response_model=list[DocumentResponse])
async def list_documents(session: AsyncSession = Depends(get_session)):
    return (await session.scalars(select(Document).order_by(Document.created_at.desc()))).all()


@app.delete("/api/knowledge/documents/{document_id}", status_code=204)
async def delete_document(document_id: str, session: AsyncSession = Depends(get_session)) -> None:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    await session.delete(document)
    await session.commit()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    ingestor = AudioIngestor()
    context_retriever: MeetingContextRetriever | None = None
    meeting_session_id: str | None = None
    pending: set[asyncio.Task[None]] = set()
    is_streaming = False
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                raw_control = message["text"]
                is_streaming = await handle_control_message(
                    websocket, raw_control, ingestor, is_streaming
                )
                try:
                    control = json.loads(raw_control)
                except json.JSONDecodeError:
                    control = {}
                if (
                    isinstance(control, dict)
                    and control.get("type") == "audio.start"
                    and is_streaming
                ):
                    session_value = control.get("meeting_session_id")
                    if not isinstance(session_value, str) or not session_value:
                        await send_audio_error(websocket, "A meeting_session_id is required.")
                        is_streaming = False
                    else:
                        meeting_session_id = session_value
                        context_retriever = meeting_sessions.activate(
                            meeting_session_id, ingestor.source, websocket, websocket.send_json
                        )
                if isinstance(control, dict) and control.get("type") == "audio.stop":
                    await meeting_sessions.deactivate(
                        meeting_session_id, ingestor.source, websocket
                    )
                    context_retriever = None
                continue
            if "bytes" in message and message["bytes"] is not None:
                if not is_streaming:
                    await send_audio_error(websocket, "Audio frame received before audio.start.")
                    continue
                try:
                    result = ingestor.ingest(message["bytes"])
                except ValueError as error:
                    await send_audio_error(websocket, str(error))
                    continue
                await websocket.send_json(
                    {"type": "audio.level", "source": ingestor.source, "level": result.level}
                )
                for event in result.segmentation.events:
                    payload: dict[str, object] = {"type": event.type, "source": event.source}
                    if event.duration_ms is not None:
                        payload["duration_ms"] = event.duration_ms
                    await websocket.send_json(payload)
                segment = result.segmentation.completed_segment
                if segment is not None and context_retriever is not None:
                    task = asyncio.create_task(
                        emit_transcript(websocket, segment, context_retriever, meeting_session_id)
                    )
                    pending.add(task)
                    task.add_done_callback(pending.discard)
    except WebSocketDisconnect:
        pass
    finally:
        source = ingestor.source
        ingestor.stop()
        for task in pending:
            task.cancel()
        await meeting_sessions.deactivate(meeting_session_id, source, websocket)


async def emit_transcript(
    websocket: WebSocket,
    segment: CompletedSpeechSegment,
    context_retriever: MeetingContextRetriever,
    meeting_session_id: str | None,
) -> None:
    try:
        result = await transcription_service.transcribe(segment)
        if result is None:
            return
        logger.info(
            "Transcribed %s: audio=%sms wall=%sms realtime_factor=%.2f",
            result.source,
            result.duration_ms,
            result.transcription_ms,
            result.realtime_factor,
        )
        await websocket.send_json(
            {
                "type": "transcript.completed",
                "source": result.source,
                "text": result.text,
                "language": result.language,
                "duration_ms": result.duration_ms,
                "transcription_ms": result.transcription_ms,
                "realtime_factor": result.realtime_factor,
            }
        )
        context_logger.info(
            "Transcript pipeline reached session=%s source=%s",
            meeting_session_id,
            result.source,
        )
        context_logger.info(
            "Transcript completed session=%s source=%s excerpt=%r",
            meeting_session_id,
            result.source,
            result.text[:80],
        )
        meeting_sessions.add_utterance(meeting_session_id, result.source, result.text)
        context_retriever.add(result)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Transcription failed for %s audio.", segment.source)
        try:
            await websocket.send_json(
                {
                    "type": "transcript.error",
                    "source": segment.source,
                    "message": "Transcription failed; future speech segments will continue.",
                }
            )
        except RuntimeError:
            pass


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
