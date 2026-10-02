import asyncio
import struct
from collections import deque

import numpy
import pytest

from meeting_copilot_backend.audio_ingestion import (
    AudioIngestor,
    SileroSegmentValidator,
    StreamingSileroSpeechDetector,
    VADConfig,
)
from meeting_copilot_backend.speech_segmentation import (
    FRAME_BYTES,
    CompletedSpeechSegment,
    SileroSpeechSegmenter,
    SpeechSegmenter,
)

AUDIO_FORMAT = {"sample_rate": 16_000, "channels": 1, "sample_format": "s16le"}


def test_ingestor_calculates_a_non_zero_level_for_microphone_pcm() -> None:
    ingestor = AudioIngestor()
    ingestor.configure("microphone", AUDIO_FORMAT)

    result = ingestor.ingest(struct.pack("<h", 8_000) * (FRAME_BYTES // 2))

    assert ingestor.source == "microphone"
    assert result.level > 0
    assert ingestor.latest_level == result.level


def test_ingestor_rejects_an_unknown_source() -> None:
    ingestor = AudioIngestor()

    with pytest.raises(ValueError, match="system or microphone"):
        ingestor.configure("unknown", AUDIO_FORMAT)


def test_ingestor_rejects_incomplete_pcm_sample() -> None:
    ingestor = AudioIngestor()
    ingestor.configure("system", AUDIO_FORMAT)

    with pytest.raises(ValueError, match="complete 16-bit"):
        ingestor.ingest(bytes([0]))


def test_webrtc_is_the_portable_vad_default_and_hybrid_is_explicit() -> None:
    assert VADConfig.from_environment({}) == VADConfig("webrtc")
    assert VADConfig.from_environment({"VAD_PROVIDER": "hybrid"}) == VADConfig("hybrid")
    assert VADConfig.from_environment({"VAD_PROVIDER": "silero"}) == VADConfig("silero")


def test_invalid_vad_provider_is_rejected_without_automatic_fallback() -> None:
    with pytest.raises(ValueError, match="VAD_PROVIDER"):
        VADConfig.from_environment({"VAD_PROVIDER": "automatic"})


def test_experimental_silero_provider_never_constructs_webrtc_and_keeps_sources_isolated() -> None:
    detectors: list[object] = []

    class Detector:
        def is_speech(self, _frame: bytes) -> bool:
            return False

    def factory(config: VADConfig) -> Detector:
        assert config.provider == "silero"
        detector = Detector()
        detectors.append(detector)
        return detector

    system = AudioIngestor(vad_config=VADConfig("silero"), detector_factory=factory)
    microphone = AudioIngestor(vad_config=VADConfig("silero"), detector_factory=factory)
    system.configure("system", AUDIO_FORMAT)
    microphone.configure("microphone", AUDIO_FORMAT)

    assert len(detectors) == 2
    assert detectors[0] is not detectors[1]


def test_hybrid_uses_existing_webrtc_segmenter_and_creates_isolated_validators() -> None:
    validators: list[object] = []

    class Validator:
        def contains_speech(self, _segment: CompletedSpeechSegment) -> bool:
            return True

    def validator_factory() -> Validator:
        validator = Validator()
        validators.append(validator)
        return validator

    system = AudioIngestor(
        vad_config=VADConfig("hybrid"),
        validator_factory=validator_factory,
    )
    microphone = AudioIngestor(
        vad_config=VADConfig("hybrid"),
        validator_factory=validator_factory,
    )
    system.configure("system", AUDIO_FORMAT)
    microphone.configure("microphone", AUDIO_FORMAT)

    assert isinstance(system._segmenter, SpeechSegmenter)
    assert isinstance(microphone._segmenter, SpeechSegmenter)
    assert len(validators) == 2
    assert validators[0] is not validators[1]


def test_streaming_silero_keeps_short_speech_without_second_confirmation_or_hangover() -> None:
    calls = 0

    def timestamps(audio, _options):
        nonlocal calls
        calls += 1
        if calls <= 2:
            return [{"start": len(audio) - 320, "end": len(audio)}]
        return []

    detector = StreamingSileroSpeechDetector(
        timestamp_function=timestamps,
        options_factory=lambda _config: object(),
    )
    segmenter = SileroSpeechSegmenter("microphone", detector)
    completed = None
    for _ in range(29):
        result = segmenter.process(bytes(FRAME_BYTES))
        completed = completed or result.completed_segment

    assert calls == 5
    assert completed is not None
    assert completed.source == "microphone"
    assert completed.frames
    assert segmenter.finalize().completed_segment is None


def test_streaming_silero_eof_finalization_preserves_active_source_segment() -> None:
    detector = StreamingSileroSpeechDetector(
        timestamp_function=lambda audio, _options: [{"start": 0, "end": len(audio)}],
        options_factory=lambda _config: object(),
    )
    segmenter = SileroSpeechSegmenter("system", detector)
    for _ in range(12):
        segmenter.process(bytes(FRAME_BYTES))

    result = segmenter.finalize()

    assert result.completed_segment is not None
    assert result.completed_segment.source == "system"


class SequenceDetector:
    def __init__(self, decisions: list[bool]) -> None:
        self._decisions = deque(decisions)

    def is_speech(self, _frame: bytes) -> bool:
        return self._decisions.popleft()


def _marked_frame(marker: int) -> bytes:
    return bytes([marker]) * FRAME_BYTES


class RecordingValidator:
    def __init__(self, accepted: bool) -> None:
        self.accepted = accepted
        self.segments: list[CompletedSpeechSegment] = []

    def contains_speech(self, segment: CompletedSpeechSegment) -> bool:
        self.segments.append(segment)
        return self.accepted


def _web_rtc_candidate(
    ingestor: AudioIngestor,
) -> tuple[CompletedSpeechSegment, tuple[bytes, ...]]:
    frames = tuple(_marked_frame(marker) for marker in range(23))
    for frame in frames[:8]:
        ingestor.ingest(frame)
    result = None
    for frame in frames[8:]:
        result = ingestor.ingest(frame)
    assert result is not None and result.segmentation.completed_segment is not None
    return result.segmentation.completed_segment, frames


def test_hybrid_accepted_candidate_keeps_original_webrtc_pcm_byte_for_byte() -> None:
    validator = RecordingValidator(True)
    ingestor = AudioIngestor(
        SequenceDetector([True] * 8 + [False] * 15),
        vad_config=VADConfig("hybrid"),
        segment_validator=validator,
    )
    ingestor.configure("microphone", AUDIO_FORMAT)
    candidate, expected_frames = _web_rtc_candidate(ingestor)

    assert asyncio.run(ingestor.validate_segment_async(candidate))
    assert validator.segments == [candidate]
    assert candidate.frames == expected_frames
    assert b"".join(candidate.frames) == b"".join(expected_frames)


def test_hybrid_rejected_candidate_does_not_reach_transcription_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main

    validator = RecordingValidator(False)
    ingestor = AudioIngestor(
        SequenceDetector([True] * 8 + [False] * 15),
        vad_config=VADConfig("hybrid"),
        segment_validator=validator,
    )
    ingestor.configure("system", AUDIO_FORMAT)
    candidate, _ = _web_rtc_candidate(ingestor)
    transcriptions: list[CompletedSpeechSegment] = []

    async def emit(*_args: object) -> None:
        transcriptions.append(candidate)

    monkeypatch.setattr(main, "emit_transcript", emit)

    task = asyncio.run(
        main.create_transcript_task(object(), ingestor, candidate, object(), "meeting-test")
    )

    assert task is None
    assert transcriptions == []


def test_hybrid_accepted_candidate_reaches_transcription_once_without_pcm_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import main

    validator = RecordingValidator(True)
    ingestor = AudioIngestor(
        SequenceDetector([True] * 8 + [False] * 15),
        vad_config=VADConfig("hybrid"),
        segment_validator=validator,
    )
    ingestor.configure("microphone", AUDIO_FORMAT)
    candidate, expected_frames = _web_rtc_candidate(ingestor)
    transcriptions: list[CompletedSpeechSegment] = []

    async def emit(_socket: object, segment: CompletedSpeechSegment, *_args: object) -> None:
        transcriptions.append(segment)

    monkeypatch.setattr(main, "emit_transcript", emit)

    async def run() -> None:
        task = await main.create_transcript_task(
            object(), ingestor, candidate, object(), "meeting-test"
        )
        assert task is not None
        await task

    asyncio.run(run())

    assert transcriptions == [candidate]
    assert transcriptions[0].frames == expected_frames


def test_silero_raw_pre_roll_preserves_frames_before_delayed_speech_activation() -> None:
    silence, phrase_a, phrase_b, phrase_c, trailing_silence = (
        _marked_frame(marker) for marker in range(5)
    )
    segmenter = SileroSpeechSegmenter(
        "microphone",
        SequenceDetector([False, False, False, True, False]),
    )

    for frame in (silence, phrase_a, phrase_b, phrase_c):
        segmenter.process(frame)
    result = segmenter.process(trailing_silence)

    assert result.completed_segment is not None
    assert result.completed_segment.frames == (
        silence,
        phrase_a,
        phrase_b,
        phrase_c,
        trailing_silence,
    )


def test_silero_uses_its_own_end_decision_without_a_second_hangover() -> None:
    segmenter = SileroSpeechSegmenter(
        "system",
        SequenceDetector([False, True, False]),
    )

    segmenter.process(_marked_frame(0))
    started = segmenter.process(_marked_frame(1))
    ended = segmenter.process(_marked_frame(2))

    assert [event.type for event in started.events] == ["speech.started"]
    assert [event.type for event in ended.events] == ["speech.ended"]
    assert ended.completed_segment is not None
    assert ended.completed_segment.duration_ms == 20


def test_silero_negative_audio_never_creates_a_completed_segment() -> None:
    segmenter = SileroSpeechSegmenter("microphone", SequenceDetector([False] * 20))

    results = [segmenter.process(_marked_frame(0)) for _ in range(20)]

    assert all(result.completed_segment is None for result in results)
    assert segmenter.finalize().completed_segment is None


def test_silero_ingestor_flushes_active_speech_when_the_source_stops() -> None:
    ingestor = AudioIngestor(
        SequenceDetector([True]),
        vad_config=VADConfig("silero"),
    )
    ingestor.configure("microphone", AUDIO_FORMAT)
    ingestor.ingest(_marked_frame(1))

    result = ingestor.stop()

    assert result.completed_segment is not None
    assert result.completed_segment.source == "microphone"
    assert ingestor.source is None


def test_hybrid_source_stop_flushes_the_existing_webrtc_segmenter() -> None:
    ingestor = AudioIngestor(
        SequenceDetector([True] * 8),
        vad_config=VADConfig("hybrid"),
        segment_validator=RecordingValidator(True),
    )
    ingestor.configure("microphone", AUDIO_FORMAT)
    for _ in range(8):
        ingestor.ingest(_marked_frame(1))

    result = ingestor.stop()

    assert result.completed_segment is not None
    assert result.completed_segment.source == "microphone"


def test_silero_validator_uses_complete_pcm_without_trimming() -> None:
    received_audio: list[numpy.ndarray] = []
    segment = CompletedSpeechSegment("system", (_marked_frame(1), _marked_frame(2)), 40)

    def timestamps(audio, _options):
        received_audio.append(audio.copy())
        return [{"start": 0, "end": len(audio)}]

    validator = SileroSegmentValidator(
        timestamp_function=timestamps,
        options_factory=lambda _config: object(),
    )

    assert validator.contains_speech(segment)
    assert received_audio[0].shape[0] == len(b"".join(segment.frames)) // 2
