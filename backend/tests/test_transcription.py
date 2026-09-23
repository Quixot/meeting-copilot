import asyncio

from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcription import (
    BackendTranscription,
    TranscriptionService,
)

FRAME = bytes(640)


class FakeBackend:
    def __init__(self, responses: list[BackendTranscription]) -> None:
        self._responses = responses
        self.segments: list[CompletedSpeechSegment] = []

    def transcribe(self, segment: CompletedSpeechSegment) -> BackendTranscription:
        self.segments.append(segment)
        return self._responses.pop(0)


def segment(source: str, duration_ms: int = 400) -> CompletedSpeechSegment:
    return CompletedSpeechSegment(source, (FRAME,), duration_ms)


def test_transcription_service_preserves_source_and_metrics() -> None:
    backend = FakeBackend([BackendTranscription("Hello team", "en")])
    result = asyncio.run(TranscriptionService(backend).transcribe(segment("microphone")))

    assert result is not None
    assert result.source == "microphone"
    assert result.text == "Hello team"
    assert result.language == "en"
    assert result.duration_ms == 400
    assert result.transcription_ms >= 0
    assert result.realtime_factor >= 0


def test_transcription_service_keeps_order_and_source_metadata() -> None:
    backend = FakeBackend(
        [BackendTranscription("First", "en"), BackendTranscription("Second", "en")]
    )
    service = TranscriptionService(backend)

    async def transcribe_in_order():
        return [
            await service.transcribe(segment("microphone")),
            await service.transcribe(segment("system")),
        ]

    results = asyncio.run(transcribe_in_order())

    assert [result.source for result in results if result] == ["microphone", "system"]
    assert [result.text for result in results if result] == ["First", "Second"]


def test_empty_transcript_is_ignored() -> None:
    backend = FakeBackend([BackendTranscription("", "en")])

    assert asyncio.run(TranscriptionService(backend).transcribe(segment("system"))) is None
