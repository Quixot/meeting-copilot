import struct

import pytest

from meeting_copilot_backend.audio_ingestion import AudioIngestor

AUDIO_FORMAT = {"sample_rate": 16_000, "channels": 1, "sample_format": "s16le"}


def test_ingestor_calculates_a_non_zero_level_for_microphone_pcm() -> None:
    ingestor = AudioIngestor()
    ingestor.configure("microphone", AUDIO_FORMAT)

    level = ingestor.ingest(struct.pack("<hhhh", 8_000, -8_000, 8_000, -8_000))

    assert ingestor.source == "microphone"
    assert level > 0
    assert ingestor.latest_level == level


def test_ingestor_rejects_an_unknown_source() -> None:
    ingestor = AudioIngestor()

    with pytest.raises(ValueError, match="system or microphone"):
        ingestor.configure("unknown", AUDIO_FORMAT)


def test_ingestor_rejects_incomplete_pcm_sample() -> None:
    ingestor = AudioIngestor()
    ingestor.configure("system", AUDIO_FORMAT)

    with pytest.raises(ValueError, match="complete 16-bit"):
        ingestor.ingest(bytes([0]))
