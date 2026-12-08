"""Regenerate the checked-in, synthetic S1 trace without loading Whisper."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from meeting_copilot_backend.speech_benchmark_trace import SpeechBenchmarkTrace, validate_trace
from meeting_copilot_backend.transcription import TranscriptionConfig


def main(destination: Path) -> None:
    ticks = iter(
        millisecond * 1_000_000
        for millisecond in (0, 10, 200, 1000, 1001, 1037, 1038, 1039, 1200, 1201, 1210)
    )
    with tempfile.TemporaryDirectory() as temporary:
        trace = SpeechBenchmarkTrace(
            "synthetic-example",
            TranscriptionConfig(),
            {
                "video_url": None,
                "interval_start_seconds": None,
                "interval_end_seconds": None,
                "playback_speed": None,
                "interruptions": [],
            },
            runs_dir=Path(temporary),
            clock_ns=lambda: next(ticks),
        )
        trace.record("stream.started", source="system")
        chunk_id = trace.next_chunk_id("system")
        trace.record("acoustic.started", source="system", chunk_id=chunk_id)
        trace.record(
            "acoustic.ended",
            source="system",
            chunk_id=chunk_id,
            duration_ms=800,
            boundary_reason="silence",
        )
        trace.record("vad.decision", source="system", chunk_id=chunk_id, accepted=True)
        trace.record(
            "transcription.result",
            source="system",
            chunk_id=chunk_id,
            text="Can we review the deployment plan?",
            language="en",
            diagnostics=None,
            transcription_ms=36,
        )
        trace.record(
            "quality.decision", source="system", chunk_id=chunk_id, accepted=True, reasons=[]
        )
        trace.record("retrieval.trigger", source="system", chunk_id=chunk_id)
        trace.record("context.updated", result_count=0)
        trace.record("suggestion.trigger", context_count=0)
        trace.record("stream.stopped", source="system")
        trace.close()
        if not trace.wait_closed() or not validate_trace(trace.run_dir)["valid"]:
            raise RuntimeError("Synthetic speech benchmark trace was not valid")
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("trace.jsonl", "manifest.json"):
            shutil.copyfile(trace.run_dir / name, destination / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
