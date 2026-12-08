import asyncio
import json
import logging
import mimetypes
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from uuid import UUID

from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from meeting_copilot_backend.action_items import (
    ActionFilter,
    ActionItemRepository,
    ActionItemResponse,
    ActionItemStatusUpdate,
)
from meeting_copilot_backend.audio_ingestion import AudioIngestor, VADConfig
from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.embedding_profiles import profile_from_config
from meeting_copilot_backend.embeddings import EmbeddingService, SentenceTransformerEmbedder
from meeting_copilot_backend.knowledge_config import KnowledgeConfig
from meeting_copilot_backend.knowledge_database import engine, get_session, sessions
from meeting_copilot_backend.knowledge_deletion import (
    DocumentCountChanged,
    KnowledgeDeletionService,
    KnowledgeMutationCoordinator,
    StoredOriginalCleanupError,
)
from meeting_copilot_backend.knowledge_models import Document, Skill
from meeting_copilot_backend.knowledge_schemas import (
    DeleteAllDocumentsRequest,
    DeleteAllDocumentsResponse,
    DocumentResponse,
    SearchRequest,
    SearchResult,
)
from meeting_copilot_backend.knowledge_service import DocumentIngestionService
from meeting_copilot_backend.knowledge_zip import (
    ZipImportConfig,
    ZipImportError,
    ZipImportResult,
    ZipImportService,
    spool_upload,
)
from meeting_copilot_backend.meeting_history import (
    MeetingDetail,
    MeetingHistoryRepository,
    MeetingSearchResult,
    MeetingSummary,
)
from meeting_copilot_backend.meeting_sessions import MeetingSessionRegistry
from meeting_copilot_backend.relevance import RelevanceConfig, RelevanceService
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.skill_schemas import SkillDetailResponse, SkillResponse
from meeting_copilot_backend.skills import DuplicateSkillError, SkillService, resolve_skills
from meeting_copilot_backend.speech_benchmark_trace import (
    SpeechBenchmarkTrace,
    SpeechBenchmarkTraces,
)
from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.stt_debug import debug_capture_from_environment
from meeting_copilot_backend.transcript_quality import TranscriptQualityGate
from meeting_copilot_backend.transcript_repair import (
    TranscriptRepairConfig,
    create_repair_provider,
)
from meeting_copilot_backend.transcription import (
    FasterWhisperBackend,
    TranscriptionConfig,
    TranscriptionService,
)
from meeting_copilot_backend.vector_space import VectorSpaceMismatch

logger = logging.getLogger(__name__)
context_logger = logging.getLogger("meeting_copilot_backend.context")


def configure_development_logging() -> None:
    """Keep application diagnostics visible without logging WebSocket PCM frames."""

    application_logger = logging.getLogger("meeting_copilot_backend")
    application_logger.setLevel(logging.INFO)
    application_logger.propagate = False
    application_logger.disabled = False
    if not any(
        getattr(handler, "_meeting_application_handler", False)
        for handler in application_logger.handlers
    ):
        handler = logging.StreamHandler()
        handler._meeting_application_handler = True
        handler.setFormatter(logging.Formatter("%(levelname)s: %(name)s: %(message)s"))
        application_logger.addHandler(handler)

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


async def _run_embedding_warmup(service: EmbeddingService) -> None:
    try:
        await service.warmup()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Embedding warmup failed; later Knowledge Base requests can retry.")


def schedule_embedding_warmup(
    application: FastAPI,
    service: EmbeddingService,
    *,
    enabled: bool,
) -> asyncio.Task[None] | None:
    """Schedule optional warmup without delaying FastAPI availability."""
    if not enabled:
        return None

    logger.info("Embedding warmup scheduled")
    task = asyncio.create_task(_run_embedding_warmup(service))
    application.state.embedding_warmup_task = task
    return task


async def stop_embedding_warmup(application: FastAPI) -> None:
    """Cancel an unfinished optional warmup task during application shutdown."""
    task: asyncio.Task[None] | None = getattr(application.state, "embedding_warmup_task", None)
    if task is None or task.done():
        return

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def _run_transcription_warmup(service: TranscriptionService) -> None:
    try:
        logger.info("STT warmup started")
        await service.warmup()
        logger.info("STT warmup completed")
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("STT warmup failed; later transcription can retry.")


def schedule_transcription_warmup(
    application: FastAPI,
    service: TranscriptionService,
    *,
    enabled: bool,
) -> asyncio.Task[None] | None:
    if not enabled:
        return None
    task = asyncio.create_task(_run_transcription_warmup(service))
    application.state.transcription_warmup_task = task
    return task


async def stop_transcription_warmup(application: FastAPI) -> None:
    task: asyncio.Task[None] | None = getattr(application.state, "transcription_warmup_task", None)
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    profile = profile_from_config(knowledge_config)
    logging.getLogger("meeting_copilot_backend.embeddings").info(
        "Embedding policy model=%s dimensions=%s source=%s query_prefix=%r "
        "document_prefix=%r normalize=%s",
        profile.model_id,
        profile.dimensions,
        profile.local_path or "model-id/cache",
        profile.query_prefix,
        profile.document_prefix,
        profile.normalize,
    )
    schedule_embedding_warmup(
        application,
        embedding_service,
        enabled=knowledge_config.embedding_warmup_on_startup,
    )
    schedule_transcription_warmup(
        application,
        transcription_service,
        enabled=transcription_warmup_on_startup,
    )
    try:
        yield
    finally:
        await stop_embedding_warmup(application)
        await stop_transcription_warmup(application)


configure_development_logging()
knowledge_config = KnowledgeConfig()
transcription_config = TranscriptionConfig.from_environment()
transcription_warmup_on_startup = os.getenv(
    "STT_WARMUP_ON_STARTUP", "false"
).strip().casefold() in {
    "1",
    "true",
    "yes",
    "on",
}
transcription_service = TranscriptionService(
    FasterWhisperBackend(transcription_config),
    debug_capture=debug_capture_from_environment(),
)
benchmark_traces = SpeechBenchmarkTraces.from_environment(transcription_config)
vad_config = VADConfig.from_environment()
transcript_quality_gate = TranscriptQualityGate()
embedding_service = EmbeddingService(SentenceTransformerEmbedder(knowledge_config))
knowledge_service = DocumentIngestionService(embedding_service)
knowledge_mutations = KnowledgeMutationCoordinator(engine)
knowledge_deletion = KnowledgeDeletionService(knowledge_config.storage_dir)


async def ingest_zip_entry(path: str, content: bytes, metadata: dict[str, str]):
    async with sessions() as session:
        return await knowledge_service.ingest(
            path,
            mimetypes.guess_type(path)[0] or "application/octet-stream",
            content,
            session,
            source_metadata=metadata,
        )


zip_import_service = ZipImportService(ingest_zip_entry, ZipImportConfig.from_environment())
skill_service = SkillService()
retrieval_service = RetrievalService(embedding_service)
relevance_service = RelevanceService(RelevanceConfig.from_environment())
repair_config = TranscriptRepairConfig.from_env()
repair_provider = create_repair_provider(repair_config) if repair_config.enabled else None
meeting_history = MeetingHistoryRepository(sessions)
action_items = ActionItemRepository(sessions)
meeting_sessions = MeetingSessionRegistry(
    retrieval_service,
    language=transcription_config.language,
    relevance=relevance_service,
    repair=repair_provider,
    repair_timeout_seconds=repair_config.timeout_seconds,
    context_config=ContextRetrievalConfig.from_environment(),
    history=meeting_history,
    trace_event=benchmark_traces.record,
)
app = FastAPI(title="Meeting Copilot Backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["content-type", "authorization"],
)


@app.post("/api/knowledge/documents", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...), session: AsyncSession = Depends(get_session)
) -> Document:
    if not file.filename:
        raise HTTPException(400, "A filename is required.")
    try:
        content = await file.read()
        async with knowledge_mutations.lock():
            return await knowledge_service.ingest(
                file.filename, file.content_type or "", content, session
            )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/knowledge/import-zip", response_model=ZipImportResult)
async def import_knowledge_zip(file: UploadFile = File(...)) -> ZipImportResult:
    archive_name = (file.filename or "").replace("\\", "/").split("/")[-1]
    if len(archive_name) > 255:
        raise HTTPException(400, "ZIP filename exceeds 255 characters.")
    if not archive_name.casefold().endswith(".zip"):
        raise HTTPException(400, "Upload a .zip archive.")
    try:
        source = await spool_upload(file, zip_import_service.config.max_zip_bytes)
        try:
            async with knowledge_mutations.lock():
                return await zip_import_service.import_archive(archive_name, source)
        finally:
            source.close()
    except ZipImportError as error:
        raise HTTPException(error.status_code, str(error)) from error


@app.post("/api/knowledge/search", response_model=list[SearchResult])
async def search_knowledge(request: SearchRequest, session: AsyncSession = Depends(get_session)):
    try:
        return await retrieval_service.search(request.query, request.limit, session)
    except VectorSpaceMismatch as error:
        raise HTTPException(409, str(error)) from error


@app.get("/api/knowledge/documents", response_model=list[DocumentResponse])
async def list_documents(session: AsyncSession = Depends(get_session)):
    return (await session.scalars(select(Document).order_by(Document.created_at.desc()))).all()


@app.post("/api/knowledge/documents/delete-all", response_model=DeleteAllDocumentsResponse)
async def delete_all_documents(
    request: DeleteAllDocumentsRequest,
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_session),
) -> DeleteAllDocumentsResponse:
    configured_token = os.getenv("KB_DELETE_ALL_TOKEN", "")
    if len(configured_token) < 16:
        raise HTTPException(503, "Bulk deletion is disabled; configure KB_DELETE_ALL_TOKEN.")
    scheme, _, supplied_token = (authorization or "").partition(" ")
    if scheme.casefold() != "bearer" or not secrets.compare_digest(
        supplied_token.encode("utf-8"), configured_token.encode("utf-8")
    ):
        raise HTTPException(401, "Bulk deletion authorization failed.")
    try:
        async with knowledge_mutations.lock():
            deleted = await knowledge_deletion.delete_all(session, request.expected_count)
    except DocumentCountChanged as error:
        raise HTTPException(409, str(error)) from error
    except StoredOriginalCleanupError as error:
        raise HTTPException(500, str(error)) from error
    return DeleteAllDocumentsResponse(deleted=deleted)


@app.delete("/api/knowledge/documents/{document_id}", status_code=204)
async def delete_document(document_id: str, session: AsyncSession = Depends(get_session)) -> None:
    async with knowledge_mutations.lock():
        document = await session.get(Document, document_id)
        if document is None:
            raise HTTPException(404, "Document not found.")
        await session.delete(document)
        await session.commit()


@app.get("/api/skills", response_model=list[SkillResponse])
async def list_skills(session: AsyncSession = Depends(get_session)):
    statement = select(Skill).order_by(Skill.created_at.desc(), Skill.id.desc())
    return (await session.scalars(statement)).all()


@app.post("/api/skills/upload", response_model=SkillDetailResponse)
async def upload_skill(file: UploadFile = File(...), session: AsyncSession = Depends(get_session)):
    if not file.filename:
        raise HTTPException(400, "A filename is required.")
    try:
        return await skill_service.upload(file.filename, await file.read(), session)
    except DuplicateSkillError as error:
        raise HTTPException(409, str(error)) from error
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.get("/api/skills/{skill_id}", response_model=SkillDetailResponse)
async def get_skill(skill_id: UUID, session: AsyncSession = Depends(get_session)):
    skill = await session.get(Skill, skill_id)
    if skill is None:
        raise HTTPException(404, "Skill not found.")
    return skill


@app.delete("/api/skills/{skill_id}", status_code=204)
async def delete_skill(skill_id: UUID, session: AsyncSession = Depends(get_session)) -> None:
    skill = await session.get(Skill, skill_id)
    if skill is None:
        raise HTTPException(404, "Skill not found.")
    await session.delete(skill)
    await session.commit()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meetings", response_model=list[MeetingSummary])
async def list_meetings(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=10_000)
) -> list[MeetingSummary]:
    return await meeting_history.list_meetings(limit, offset)


@app.get("/api/action-items", response_model=list[ActionItemResponse])
async def list_action_items(
    status: ActionFilter = "open",
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=10_000),
) -> list[ActionItemResponse]:
    return await action_items.list_items(status, limit, offset)


@app.patch("/api/action-items/{item_id}", response_model=ActionItemResponse)
async def update_action_item(item_id: UUID, request: ActionItemStatusUpdate) -> ActionItemResponse:
    item = await action_items.update_status(item_id, request.status)
    if item is None:
        raise HTTPException(404, "Action item not found.")
    return item


@app.get("/api/meetings/search", response_model=list[MeetingSearchResult])
async def search_meetings(
    q: str = Query(min_length=1, max_length=200),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=10_000),
) -> list[MeetingSearchResult]:
    try:
        return await meeting_history.search_meetings(q, limit, offset)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/api/meetings/{meeting_id}", response_model=MeetingDetail)
async def get_meeting(meeting_id: UUID) -> MeetingDetail:
    meeting = await meeting_history.get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(404, "Meeting not found.")
    return meeting


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    ingestor = AudioIngestor(vad_config=vad_config)
    context_retriever: MeetingContextRetriever | None = None
    meeting_session_id: str | None = None
    benchmark_trace: SpeechBenchmarkTrace | None = None
    active_chunk_id: str | None = None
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
                try:
                    control = json.loads(raw_control)
                except json.JSONDecodeError:
                    control = {}
                final_segment = None
                source_before_stop = None
                if isinstance(control, dict) and control.get("type") == "audio.stop":
                    source_before_stop = ingestor.source
                    final_segment = ingestor.finalize().completed_segment
                    if final_segment is not None and benchmark_trace is not None:
                        active_chunk_id = active_chunk_id or benchmark_trace.next_chunk_id(
                            final_segment.source
                        )
                        benchmark_trace.record(
                            "acoustic.ended",
                            source=final_segment.source,
                            chunk_id=active_chunk_id,
                            duration_ms=final_segment.duration_ms,
                            boundary_reason="stop",
                        )
                is_streaming = await handle_control_message(
                    websocket, raw_control, ingestor, is_streaming
                )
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
                        skill_ids = control.get("active_skill_ids", [])
                        if not isinstance(skill_ids, list) or not all(
                            isinstance(item, str) for item in skill_ids
                        ):
                            await send_audio_error(
                                websocket, "active_skill_ids must be an array of UUID strings."
                            )
                            is_streaming = False
                        else:

                            async def resolve_selected(ids: list[str]):
                                async with sessions() as session:
                                    return await resolve_skills(ids, session)

                            try:
                                context_retriever = await meeting_sessions.activate_with_skills(
                                    meeting_session_id,
                                    ingestor.source,
                                    websocket,
                                    websocket.send_json,
                                    skill_ids,
                                    resolve_selected,
                                )
                            except ValueError as error:
                                await send_audio_error(websocket, str(error))
                                is_streaming = False
                            else:
                                benchmark_trace = benchmark_traces.acquire(meeting_session_id)
                                if benchmark_trace is not None:
                                    benchmark_trace.record("stream.started", source=ingestor.source)
                                await websocket.send_json(
                                    {
                                        "type": "audio.status",
                                        "source": ingestor.source,
                                        "status": "streaming",
                                    }
                                )
                if isinstance(control, dict) and control.get("type") == "audio.stop":
                    if final_segment is not None and context_retriever is not None:
                        arguments = (
                            websocket,
                            ingestor,
                            final_segment,
                            context_retriever,
                            meeting_session_id,
                        )
                        task = (
                            await create_transcript_task(
                                *arguments, trace=benchmark_trace, chunk_id=active_chunk_id
                            )
                            if benchmark_trace is not None
                            else await create_transcript_task(*arguments)
                        )
                        if task is not None:
                            pending.add(task)
                            task.add_done_callback(pending.discard)
                    if pending:
                        await asyncio.gather(*tuple(pending), return_exceptions=True)
                    completed = await meeting_sessions.deactivate(
                        meeting_session_id, source_before_stop, websocket, finalize=True
                    )
                    if benchmark_trace is not None:
                        benchmark_trace.record("stream.stopped", source=source_before_stop)
                        benchmark_traces.release(meeting_session_id)
                        benchmark_trace = None
                        active_chunk_id = None
                    await websocket.send_json(
                        {
                            "type": "audio.stop.completed",
                            "session_id": meeting_session_id,
                            "meeting_completed": completed,
                        }
                    )
                    context_retriever = None
                continue
            if "bytes" in message and message["bytes"] is not None:
                if not is_streaming:
                    await send_audio_error(websocket, "Audio frame received before audio.start.")
                    continue
                try:
                    result = await ingestor.ingest_async(message["bytes"])
                except (RuntimeError, ValueError) as error:
                    await send_audio_error(websocket, str(error))
                    continue
                await websocket.send_json(
                    {"type": "audio.level", "source": ingestor.source, "level": result.level}
                )
                for event in result.segmentation.events:
                    if benchmark_trace is not None:
                        if event.type == "speech.started":
                            active_chunk_id = benchmark_trace.next_chunk_id(event.source)
                            benchmark_trace.record(
                                "acoustic.started", source=event.source, chunk_id=active_chunk_id
                            )
                        elif event.type == "speech.ended":
                            active_chunk_id = active_chunk_id or benchmark_trace.next_chunk_id(
                                event.source
                            )
                            benchmark_trace.record(
                                "acoustic.ended",
                                source=event.source,
                                chunk_id=active_chunk_id,
                                duration_ms=event.duration_ms,
                                boundary_reason=(
                                    "silero_end" if vad_config.provider == "silero" else "silence"
                                ),
                            )
                    payload: dict[str, object] = {"type": event.type, "source": event.source}
                    if event.duration_ms is not None:
                        payload["duration_ms"] = event.duration_ms
                    await websocket.send_json(payload)
                segment = result.segmentation.completed_segment
                if segment is not None and context_retriever is not None:
                    arguments = (
                        websocket,
                        ingestor,
                        segment,
                        context_retriever,
                        meeting_session_id,
                    )
                    task = (
                        await create_transcript_task(
                            *arguments, trace=benchmark_trace, chunk_id=active_chunk_id
                        )
                        if benchmark_trace is not None
                        else await create_transcript_task(*arguments)
                    )
                    active_chunk_id = None
                    if task is not None:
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
        if benchmark_trace is not None:
            benchmark_trace.record("stream.disconnected", source=source)
            benchmark_traces.release(meeting_session_id)


async def emit_transcript(
    websocket: WebSocket,
    segment: CompletedSpeechSegment,
    context_retriever: MeetingContextRetriever,
    meeting_session_id: str | None,
    *,
    trace: SpeechBenchmarkTrace | None = None,
    chunk_id: str | None = None,
) -> None:
    raw_observed = False
    try:
        if trace is None:
            result = await transcription_service.transcribe(segment)
        else:

            def observe_result(transcription, elapsed_ms: int) -> None:
                nonlocal raw_observed
                raw_observed = True
                trace.record(
                    "transcription.result",
                    source=segment.source,
                    chunk_id=chunk_id,
                    text=transcription.text,
                    language=transcription.language,
                    diagnostics=(
                        asdict(transcription.diagnostics)
                        if transcription.diagnostics is not None
                        else None
                    ),
                    transcription_ms=elapsed_ms,
                )

            result = await transcription_service.transcribe(segment, observe_result=observe_result)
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
        decision = transcript_quality_gate.evaluate(result.text)
        if trace is not None:
            trace.record(
                "quality.decision",
                source=result.source,
                chunk_id=chunk_id,
                accepted=decision.accepted_for_reasoning,
                reasons=[reason.value for reason in decision.reasons],
            )
        context_logger.info(
            "Transcript quality session=%s source=%s accepted_for_reasoning=%s reasons=%s",
            meeting_session_id,
            result.source,
            decision.accepted_for_reasoning,
            [reason.value for reason in decision.reasons],
        )
        diagnostics = decision.diagnostics
        transcription_diagnostics = result.diagnostics
        context_logger.debug(
            (
                "Transcript quality source=%s accepted=%s reasons=%s tokens=%s unique=%s "
                "filler_ratio=%.2f dominant_token_ratio=%.2f no_speech_prob=%s "
                "avg_logprob=%s compression_ratio=%s"
            ),
            result.source,
            decision.accepted_for_reasoning,
            [reason.value for reason in decision.reasons],
            diagnostics.token_count,
            diagnostics.unique_token_count,
            diagnostics.filler_ratio,
            diagnostics.dominant_token_ratio,
            (
                transcription_diagnostics.no_speech_prob
                if transcription_diagnostics is not None
                else None
            ),
            (
                transcription_diagnostics.avg_logprob
                if transcription_diagnostics is not None
                else None
            ),
            (
                transcription_diagnostics.compression_ratio
                if transcription_diagnostics is not None
                else None
            ),
        )
        if not decision.accepted_for_reasoning:
            context_logger.info(
                "Transcript rejected for reasoning session=%s source=%s reasons=%s tokens=%s",
                meeting_session_id,
                result.source,
                [reason.value for reason in decision.reasons],
                diagnostics.token_count,
            )
            return

        context_logger.debug(
            "Transcript accepted for reasoning session=%s source=%s",
            meeting_session_id,
            result.source,
        )
        meeting_sessions.add_utterance(meeting_session_id, result.source, result.text)
        if trace is not None:
            trace.record("retrieval.trigger", source=result.source, chunk_id=chunk_id)
        context_retriever.add(result)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Transcription failed for %s audio.", segment.source)
        if trace is not None:
            trace.record(
                "pipeline.error" if raw_observed else "transcription.error",
                source=segment.source,
                chunk_id=chunk_id,
            )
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


async def create_transcript_task(
    websocket: WebSocket,
    ingestor: AudioIngestor,
    segment: CompletedSpeechSegment,
    context_retriever: MeetingContextRetriever,
    meeting_session_id: str | None,
    *,
    trace: SpeechBenchmarkTrace | None = None,
    chunk_id: str | None = None,
) -> asyncio.Task[None] | None:
    """Validate a completed candidate before scheduling its unchanged PCM for STT."""
    try:
        accepted = await ingestor.validate_segment_async(segment)
    except RuntimeError:
        logger.exception("VAD hybrid validation failed for %s audio.", segment.source)
        await send_audio_error(
            websocket,
            "Silero validation failed; future speech segments will continue.",
        )
        if trace is not None:
            trace.record("vad.decision", source=segment.source, chunk_id=chunk_id, accepted=False)
        return None
    if trace is not None:
        trace.record("vad.decision", source=segment.source, chunk_id=chunk_id, accepted=accepted)
    if not accepted:
        logger.debug(
            "VAD hybrid rejected completed segment source=%s audio_ms=%s",
            segment.source,
            segment.duration_ms,
        )
        return None
    if trace is None:
        return asyncio.create_task(
            emit_transcript(websocket, segment, context_retriever, meeting_session_id)
        )
    return asyncio.create_task(
        emit_transcript(
            websocket,
            segment,
            context_retriever,
            meeting_session_id,
            trace=trace,
            chunk_id=chunk_id,
        )
    )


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
