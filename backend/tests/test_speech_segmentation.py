from collections import deque

from meeting_copilot_backend.speech_segmentation import FRAME_BYTES, SpeechSegmenter


class MockDetector:
    def __init__(self, decisions: list[bool]) -> None:
        self._decisions = deque(decisions)

    def is_speech(self, frame: bytes) -> bool:
        return self._decisions.popleft()


FRAME = bytes(FRAME_BYTES)


def process(decisions: list[bool], source: str = "microphone"):
    segmenter = SpeechSegmenter(source, MockDetector(decisions))
    return [segmenter.process(FRAME) for _ in decisions]


def events(results: list[object]) -> list[str]:
    return [event.type for result in results for event in result.events]


def test_silence_does_not_produce_speech_events() -> None:
    assert events(process([False] * 40)) == []


def test_one_short_voiced_burst_does_not_start_speech() -> None:
    assert events(process([True] * 5 + [False] * 20)) == []


def test_sustained_voiced_frames_start_speech_after_160_ms() -> None:
    results = process([True] * 8)

    assert events(results) == ["speech.started"]


def test_sustained_speech_produces_one_start_and_one_end() -> None:
    results = process([True] * 12 + [False] * 15)

    assert events(results) == ["speech.started", "speech.ended"]
    ended = results[-1]
    assert ended.events[0].duration_ms == 240
    assert ended.completed_segment is not None


def test_finalize_flushes_active_speech_at_end_of_stream() -> None:
    segmenter = SpeechSegmenter("microphone", MockDetector([True] * 8))
    for _ in range(8):
        segmenter.process(FRAME)

    result = segmenter.finalize()

    assert [event.type for event in result.events] == ["speech.ended"]
    assert result.events[0].duration_ms == 160
    assert result.completed_segment is not None
    assert not segmenter.is_speaking


def test_short_internal_pause_does_not_split_an_utterance() -> None:
    results = process([True] * 8 + [False] * 5 + [True] * 5 + [False] * 15)

    assert events(results) == ["speech.started", "speech.ended"]


def test_long_silence_ends_an_utterance() -> None:
    results = process([True] * 8 + [False] * 15)

    assert events(results) == ["speech.started", "speech.ended"]
    assert results[-1].events[0].duration_ms == 160


def test_sources_keep_speech_state_independent() -> None:
    system = SpeechSegmenter("system", MockDetector([False] * 23))
    microphone = SpeechSegmenter("microphone", MockDetector([True] * 8 + [False] * 15))

    for _ in range(8):
        system.process(FRAME)
        microphone.process(FRAME)
    assert not system.is_speaking
    assert microphone.is_speaking

    for _ in range(15):
        system.process(FRAME)
        microphone.process(FRAME)
    assert not system.is_speaking
    assert not microphone.is_speaking
