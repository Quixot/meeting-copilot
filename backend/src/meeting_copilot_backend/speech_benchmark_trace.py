"""Opt-in, text-only speech benchmark traces written off the audio event loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import queue
import re
import threading
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from meeting_copilot_backend.transcription import TranscriptionConfig

logger = logging.getLogger("meeting_copilot_backend.speech_benchmark")

TRACE_VERSION = 1
MAX_TEXT_CHARS = 32_768
DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[2] / "data/speech_benchmark/runs"
EVENT_TYPES = frozenset(
    {
        "stream.started",
        "stream.stopped",
        "stream.disconnected",
        "acoustic.started",
        "acoustic.ended",
        "vad.decision",
        "transcription.result",
        "transcription.error",
        "pipeline.error",
        "quality.decision",
        "retrieval.trigger",
        "context.updated",
        "context.error",
        "suggestion.trigger",
        "suggestion.started",
        "suggestion.updated",
        "suggestion.error",
    }
)
EVENT_FIELDS = {
    "stream.started": {"source"},
    "stream.stopped": {"source"},
    "stream.disconnected": {"source"},
    "acoustic.started": {"source", "chunk_id"},
    "acoustic.ended": {"source", "chunk_id", "duration_ms", "boundary_reason"},
    "vad.decision": {"source", "chunk_id", "accepted"},
    "transcription.result": {
        "source",
        "chunk_id",
        "text",
        "language",
        "diagnostics",
        "transcription_ms",
    },
    "transcription.error": {"source", "chunk_id"},
    "pipeline.error": {"source", "chunk_id"},
    "quality.decision": {"source", "chunk_id", "accepted", "reasons"},
    "retrieval.trigger": {"source", "chunk_id"},
    "context.updated": {"result_count"},
    "context.error": set(),
    "suggestion.trigger": {"context_count"},
    "suggestion.started": {"generation_id"},
    "suggestion.updated": {"generation_id", "suggestion_count"},
    "suggestion.error": {"generation_id"},
}
SOURCES = frozenset({"system", "microphone"})
INTERRUPTION_KINDS = frozenset({"pause", "seek", "advertisement", "other_audio", "capture_issue"})


def _video_metadata(path: Path | None) -> dict[str, object]:
    if path is None:
        return {
            "video_url": None,
            "interval_start_seconds": None,
            "interval_end_seconds": None,
            "playback_speed": None,
            "interruptions": [],
        }
    if path.stat().st_size > 65_536:
        raise ValueError("Benchmark metadata file is too large")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {
        "video_url",
        "interval_start_seconds",
        "interval_end_seconds",
        "playback_speed",
        "interruptions",
    }:
        raise ValueError("Benchmark metadata must contain only the five documented fields")
    url = value["video_url"]
    if not isinstance(url, str):
        raise ValueError("video_url must be a YouTube URL")
    parsed = urlparse(url)
    video_id = None
    if parsed.scheme == "https" and parsed.hostname in {"youtube.com", "www.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
    elif parsed.scheme == "https" and parsed.hostname == "youtu.be":
        video_id = parsed.path.lstrip("/")
    if not isinstance(video_id, str) or re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) is None:
        raise ValueError("video_url must identify a YouTube video")
    start = value["interval_start_seconds"]
    end = value["interval_end_seconds"]
    speed = value["playback_speed"]
    if any(type(item) not in {int, float} for item in (start, end, speed)):
        raise ValueError("interval and playback speed must be numbers")
    if not all(math.isfinite(item) for item in (start, end, speed)):
        raise ValueError("interval and playback speed must be finite")
    if start < 0 or end <= start or speed <= 0:
        raise ValueError("interval and playback speed are invalid")
    interruptions = value["interruptions"]
    if not isinstance(interruptions, list) or any(
        not isinstance(item, dict)
        or set(item) != {"at_seconds", "kind"}
        or type(item["at_seconds"]) not in {int, float}
        or not math.isfinite(item["at_seconds"])
        or item["at_seconds"] < 0
        or not isinstance(item["kind"], str)
        or item["kind"] not in INTERRUPTION_KINDS
        for item in interruptions
    ):
        raise ValueError("interruptions must contain only at_seconds and a documented kind")
    return {
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "interval_start_seconds": start,
        "interval_end_seconds": end,
        "playback_speed": speed,
        "interruptions": interruptions,
    }


def _stt_metadata(config: TranscriptionConfig) -> dict[str, object]:
    full = asdict(config)
    fingerprint = hashlib.sha256(
        json.dumps(full, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    full.pop("hotwords")
    full["hotwords_present"] = bool(config.hotwords)
    full["fingerprint_sha256"] = fingerprint
    return full


class SpeechBenchmarkTrace:
    """One meeting run; producers only enqueue immutable event dictionaries."""

    def __init__(
        self,
        session_id: str,
        stt_config: TranscriptionConfig,
        video: dict[str, object],
        *,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        queue_capacity: int = 512,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if queue_capacity <= 0:
            raise ValueError("queue_capacity must be positive")
        self.run_id = str(uuid4())
        self.run_dir = runs_dir / self.run_id
        self._session_id = session_id
        self._stt = _stt_metadata(stt_config)
        self._video = video.copy()
        self._clock_ns = clock_ns
        self._start_ns = clock_ns()
        self._started_utc = datetime.now(timezone.utc).isoformat()
        self._queue: queue.Queue[dict[str, object]] = queue.Queue(maxsize=queue_capacity)
        self._closing = threading.Event()
        self._finished = threading.Event()
        self._sequence = 0
        self._chunk_sequence = 0
        self._dropped = 0
        self._written = 0
        self._counts: Counter[str] = Counter()
        self._writer_error: str | None = None
        self._thread = threading.Thread(
            target=self._write, name="speech-benchmark-trace", daemon=True
        )
        self._thread.start()

    @property
    def dropped_events(self) -> int:
        return self._dropped

    @property
    def writer_error(self) -> str | None:
        return self._writer_error

    def next_chunk_id(self, source: str) -> str:
        self._chunk_sequence += 1
        return f"{source}-{self._chunk_sequence:06d}"

    def record(self, event_type: str, *, source: str | None = None, **fields: object) -> None:
        if self._closing.is_set() or event_type not in EVENT_TYPES:
            return
        try:
            supplied_fields = set(fields) | ({"source"} if source is not None else set())
            if supplied_fields != EVENT_FIELDS[event_type]:
                raise ValueError("unexpected speech benchmark event fields")
            self._sequence += 1
            if event_type == "transcription.result" and (
                not isinstance(fields["text"], str) or len(fields["text"]) > MAX_TEXT_CHARS
            ):
                self._dropped += 1
                logger.warning("Speech benchmark text event too large run=%s", self.run_id)
                return
            event: dict[str, object] = {
                "version": TRACE_VERSION,
                "seq": self._sequence,
                "t_ms": round((self._clock_ns() - self._start_ns) / 1_000_000, 3),
                "type": event_type,
            }
            if source is not None:
                event["source"] = source
            event.update(fields)
            self._queue.put_nowait(event)
        except queue.Full:
            self._dropped += 1
            if self._dropped == 1 or self._dropped & (self._dropped - 1) == 0:
                logger.warning(
                    "Speech benchmark trace overflow run=%s dropped=%s", self.run_id, self._dropped
                )
        except Exception:
            self._dropped += 1
            logger.warning("Speech benchmark trace event failed run=%s", self.run_id, exc_info=True)

    def close(self) -> None:
        self._closing.set()

    def wait_closed(self, timeout: float = 5.0) -> bool:
        """For tooling/tests only; never call from capture, STT, or RAG paths."""
        return self._finished.wait(timeout)

    def _manifest(self, status: str) -> dict[str, object]:
        return {
            "version": TRACE_VERSION,
            "run_id": self.run_id,
            "session_id": self._session_id,
            "status": status,
            "started_utc": self._started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat()
            if status != "recording"
            else None,
            "clock": "backend_monotonic_relative_ms",
            "capture_channels_are_speakers": False,
            "audio_recorded": False,
            "stt": self._stt,
            "video": self._video,
            "event_counts": dict(self._counts),
            "written_events": self._written,
            "dropped_events": self._dropped,
            "writer_error": self._writer_error,
        }

    def _write_manifest(self, status: str) -> None:
        temporary = self.run_dir / "manifest.json.tmp"
        temporary.write_text(json.dumps(self._manifest(status), indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.run_dir / "manifest.json")

    def _write(self) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=False)
            self._write_manifest("recording")
            with (self.run_dir / "trace.jsonl").open("w", encoding="utf-8") as output:
                while not self._closing.is_set() or not self._queue.empty():
                    try:
                        event = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    output.write(
                        json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
                    self._written += 1
                    self._counts[str(event["type"])] += 1
            self._write_manifest("complete")
            logger.info(
                "Speech benchmark trace complete run=%s written=%s dropped=%s",
                self.run_id,
                self._written,
                self._dropped,
            )
        except Exception as error:
            self._writer_error = type(error).__name__
            logger.warning(
                "Speech benchmark trace writer failed run=%s error=%s",
                self.run_id,
                self._writer_error,
            )
            try:
                if self.run_dir.is_dir():
                    self._write_manifest("failed")
            except OSError:
                pass
        finally:
            self._finished.set()


class SpeechBenchmarkTraces:
    """Opt-in per-session trace lifecycle shared by both capture channels."""

    def __init__(
        self,
        stt_config: TranscriptionConfig,
        *,
        enabled: bool = False,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        video: dict[str, object] | None = None,
    ) -> None:
        self.enabled = enabled
        self._stt_config = stt_config
        self._runs_dir = runs_dir
        self._video = video or _video_metadata(None)
        self._sessions: dict[str, tuple[SpeechBenchmarkTrace, int]] = {}

    @classmethod
    def from_environment(
        cls,
        stt_config: TranscriptionConfig,
        environ: dict[str, str] | None = None,
        *,
        runs_dir: Path = DEFAULT_RUNS_DIR,
    ) -> SpeechBenchmarkTraces:
        environment = os.environ if environ is None else environ
        enabled = environment.get("SPEECH_BENCHMARK_TRACE", "false").strip().casefold() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not enabled:
            return cls(stt_config, runs_dir=runs_dir)
        metadata_path = environment.get("SPEECH_BENCHMARK_METADATA_FILE")
        try:
            video = _video_metadata(Path(metadata_path) if metadata_path else None)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            logger.warning(
                "Speech benchmark metadata invalid; recording disabled: %s", type(error).__name__
            )
            return cls(stt_config, runs_dir=runs_dir)
        return cls(stt_config, enabled=True, runs_dir=runs_dir, video=video)

    def acquire(self, session_id: str) -> SpeechBenchmarkTrace | None:
        if not self.enabled:
            return None
        if session_id in self._sessions:
            trace, count = self._sessions[session_id]
            self._sessions[session_id] = trace, count + 1
            return trace
        try:
            trace = SpeechBenchmarkTrace(
                session_id, self._stt_config, self._video, runs_dir=self._runs_dir
            )
        except Exception:
            logger.warning("Speech benchmark trace startup failed", exc_info=True)
            return None
        self._sessions[session_id] = trace, 1
        logger.info("Speech benchmark trace started run=%s", trace.run_id)
        return trace

    def get(self, session_id: str | None) -> SpeechBenchmarkTrace | None:
        if session_id is None:
            return None
        state = self._sessions.get(session_id)
        return state[0] if state else None

    def release(self, session_id: str | None) -> None:
        if session_id is None or session_id not in self._sessions:
            return
        trace, count = self._sessions[session_id]
        if count > 1:
            self._sessions[session_id] = trace, count - 1
        else:
            self._sessions.pop(session_id)
            trace.close()

    def record(self, session_id: str | None, event_type: str, **fields: object) -> None:
        try:
            trace = self.get(session_id)
            if trace is not None:
                trace.record(event_type, **fields)
        except Exception:
            logger.warning("Speech benchmark trace hook failed", exc_info=True)


def validate_trace(run_dir: Path) -> dict[str, object]:
    """Validate a completed S1 trace without loading audio, Whisper, or a database."""
    errors: list[str] = []
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != TRACE_VERSION:
        raise ValueError("Invalid trace manifest version")
    if manifest.get("clock") != "backend_monotonic_relative_ms":
        errors.append("invalid clock metadata")
    stt = manifest.get("stt")
    if (
        not isinstance(stt, dict)
        or not isinstance(stt.get("model_name"), str)
        or not isinstance(stt.get("fingerprint_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", stt["fingerprint_sha256"]) is None
        or "hotwords" in stt
    ):
        errors.append("invalid STT metadata")
    if manifest.get("status") != "complete":
        errors.append("manifest is not complete")
    if manifest.get("dropped_events"):
        errors.append(f"recorder dropped {manifest['dropped_events']} events")
    if manifest.get("writer_error"):
        errors.append("recorder writer failed")
    counts: Counter[str] = Counter()
    chunks: dict[str, list[dict[str, object]]] = {}
    streams: dict[str, int] = {}
    common = {"version", "seq", "t_ms", "type"}
    previous_seq = 0
    previous_t = -1.0
    with (run_dir / "trace.jsonl").open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"line {line_number}: invalid JSON")
                continue
            if not isinstance(event, dict) or event.get("version") != TRACE_VERSION:
                errors.append(f"line {line_number}: invalid event schema version")
                continue
            kind = event.get("type")
            seq = event.get("seq")
            timestamp = event.get("t_ms")
            if (
                not isinstance(kind, str)
                or kind not in EVENT_TYPES
                or type(seq) is not int
                or type(timestamp) not in {int, float}
            ):
                errors.append(f"line {line_number}: invalid event fields")
                continue
            if set(event) != common | EVENT_FIELDS[kind]:
                errors.append(f"line {line_number}: invalid event schema")
            if seq != previous_seq + 1:
                errors.append(f"line {line_number}: event sequence gap or reversal")
            if timestamp < previous_t or timestamp < 0:
                errors.append(f"line {line_number}: timestamp reversal")
            if not math.isfinite(timestamp):
                errors.append(f"line {line_number}: non-finite timestamp")
            previous_seq, previous_t = seq, timestamp
            counts[kind] += 1
            if "source" in event and (
                not isinstance(event["source"], str) or event["source"] not in SOURCES
            ):
                errors.append(f"line {line_number}: invalid source")
            chunk_id = event.get("chunk_id")
            if "chunk_id" in EVENT_FIELDS[kind]:
                if not isinstance(chunk_id, str) or not chunk_id:
                    errors.append(f"line {line_number}: missing chunk_id")
                    continue
                chunks.setdefault(chunk_id, []).append(event)
                if (
                    isinstance(event.get("source"), str)
                    and event["source"] in SOURCES
                    and re.fullmatch(rf"{event['source']}-[0-9]{{6,}}", chunk_id) is None
                ):
                    errors.append(f"line {line_number}: chunk_id does not match source")
            if kind == "stream.started":
                streams[str(event.get("source"))] = streams.get(str(event.get("source")), 0) + 1
            if kind in {"stream.stopped", "stream.disconnected"}:
                source_name = str(event.get("source"))
                streams[source_name] = streams.get(source_name, 0) - 1
                if streams[source_name] < 0:
                    errors.append(f"line {line_number}: stream closed before start")
            if kind == "acoustic.ended" and (
                type(event.get("duration_ms")) is not int
                or event["duration_ms"] <= 0
                or event.get("boundary_reason") not in {"silence", "silero_end", "stop"}
            ):
                errors.append(f"line {line_number}: invalid acoustic end")
            if kind == "transcription.result" and (
                not isinstance(event.get("text"), str)
                or not isinstance(event.get("language"), str)
                or type(event.get("transcription_ms")) is not int
                or event["transcription_ms"] < 0
            ):
                errors.append(f"line {line_number}: invalid transcription result")
            if (
                kind in {"vad.decision", "quality.decision"}
                and type(event.get("accepted")) is not bool
            ):
                errors.append(f"line {line_number}: invalid quality decision")
            if kind == "quality.decision" and (
                not isinstance(event.get("reasons"), list)
                or not all(isinstance(item, str) for item in event["reasons"])
            ):
                errors.append(f"line {line_number}: invalid quality reasons")
            if kind == "transcription.result":
                diagnostics = event.get("diagnostics")
                if diagnostics is not None and (
                    not isinstance(diagnostics, dict)
                    or set(diagnostics)
                    != {"segment_count", "no_speech_prob", "avg_logprob", "compression_ratio"}
                ):
                    errors.append(f"line {line_number}: invalid diagnostics")
            count_field = {
                "context.updated": "result_count",
                "suggestion.trigger": "context_count",
                "suggestion.updated": "suggestion_count",
            }.get(kind)
            if count_field and (type(event.get(count_field)) is not int or event[count_field] < 0):
                errors.append(f"line {line_number}: invalid {count_field}")
            if kind.startswith("suggestion.") and kind != "suggestion.trigger":
                if not isinstance(event.get("generation_id"), str):
                    errors.append(f"line {line_number}: invalid generation_id")
    for source_name, open_count in streams.items():
        if open_count != 0:
            errors.append(f"source {source_name}: missing stream close")
    for chunk_id, events in chunks.items():
        kinds = [str(item["type"]) for item in events]
        sources = {item.get("source") for item in events}
        if len(sources) != 1:
            errors.append(f"chunk {chunk_id}: source changed")
        for required in ("acoustic.started", "acoustic.ended", "vad.decision"):
            if kinds.count(required) != 1:
                errors.append(f"chunk {chunk_id}: missing or duplicate {required}")
        if all(
            required in kinds for required in ("acoustic.started", "acoustic.ended", "vad.decision")
        ):
            if kinds.index("acoustic.started") > kinds.index("acoustic.ended") or kinds.index(
                "acoustic.ended"
            ) > kinds.index("vad.decision"):
                errors.append(f"chunk {chunk_id}: acoustic/VAD order is invalid")
        vad = next((item for item in events if item["type"] == "vad.decision"), None)
        result = next((item for item in events if item["type"] == "transcription.result"), None)
        quality = next((item for item in events if item["type"] == "quality.decision"), None)
        if vad is not None:
            if (
                vad.get("accepted") is True
                and result is None
                and "transcription.error" not in kinds
            ):
                errors.append(f"chunk {chunk_id}: accepted VAD has no Whisper outcome")
            if vad.get("accepted") is False and result is not None:
                errors.append(f"chunk {chunk_id}: rejected VAD reached Whisper")
        if kinds.count("transcription.result") > 1 or kinds.count("quality.decision") > 1:
            errors.append(f"chunk {chunk_id}: duplicate Whisper or quality outcome")
        if result is not None:
            if result.get("text") and quality is None and "pipeline.error" not in kinds:
                errors.append(f"chunk {chunk_id}: nonempty result lacks quality decision")
            if not result.get("text") and quality is not None:
                errors.append(f"chunk {chunk_id}: empty result reached quality gate")
            if quality is not None and kinds.index("transcription.result") > kinds.index(
                "quality.decision"
            ):
                errors.append(f"chunk {chunk_id}: quality preceded Whisper")
        if "retrieval.trigger" in kinds and (
            quality is None or quality.get("accepted") is not True
        ):
            errors.append(f"chunk {chunk_id}: retrieval triggered without accepted text")
        if (
            quality is not None
            and quality.get("accepted") is True
            and "retrieval.trigger" not in kinds
        ):
            if "pipeline.error" not in kinds:
                errors.append(f"chunk {chunk_id}: accepted text lacks retrieval trigger")
    if manifest.get("written_events") != sum(counts.values()):
        errors.append("manifest written_events differs from trace")
    if manifest.get("event_counts") != dict(counts):
        errors.append("manifest event_counts differs from trace")
    return {"valid": not errors, "errors": errors, "counts": dict(counts), "chunks": len(chunks)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a local speech benchmark trace")
    parser.add_argument("command", choices=["validate"])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    report = validate_trace(args.run_dir)
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
