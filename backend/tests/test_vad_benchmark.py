from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from meeting_copilot_backend.speech_segmentation import FRAME_BYTES
from meeting_copilot_backend.stt_benchmark import BenchmarkCorpus, BenchmarkSample, main
from meeting_copilot_backend.vad_benchmark import (
    SileroBenchmarkDetector,
    SileroVADConfig,
    VADBenchmarkRunner,
    VADResult,
    VADSegment,
    WebRtcBenchmarkDetector,
    aggregate_vad_metrics,
    format_hard_negative_silero_check,
    load_diagnostic_wav,
    run_hard_negative_silero_check,
    write_vad_report,
)


class Decisions:
    def __init__(self, values: list[bool]) -> None:
        self._values = iter(values)

    def is_speech(self, _frame: bytes) -> bool:
        return next(self._values)


def test_webrtc_adapter_reuses_confirmation_preroll_and_eof_flush() -> None:
    detector = WebRtcBenchmarkDetector(detector_factory=lambda: Decisions([True] * 8))

    result = detector.detect(bytes(FRAME_BYTES * 8))

    assert result.detected_speech is True
    assert result.segments == (VADSegment(0, 2_560),)
    assert result.total_speech_seconds == pytest.approx(0.16)
    assert detector.configuration() == {
        "aggressiveness": 3,
        "pre_roll_ms": 200,
        "min_speech_ms": 160,
        "min_silence_ms": 300,
    }


def test_webrtc_adapter_flushes_multiple_completed_segments_and_resets_per_file() -> None:
    decisions = [True] * 8 + [False] * 15 + [True] * 8 + [False] * 15
    detector = WebRtcBenchmarkDetector(detector_factory=lambda: Decisions(decisions))

    result = detector.detect(bytes(FRAME_BYTES * len(decisions)))

    assert len(result.segments) == 2
    assert all(segment.end_sample > segment.start_sample for segment in result.segments)


def test_silero_adapter_uses_explicit_options_and_converts_timestamps() -> None:
    seen: dict[str, object] = {}

    def options_factory(config: SileroVADConfig) -> dict[str, object]:
        seen["config"] = config
        return {"options": "fixture"}

    def timestamps(audio, options):
        seen["audio_size"] = len(audio)
        seen["options"] = options
        return [{"start": 160, "end": 800}, {"start": 960, "end": 1_600}]

    detector = SileroBenchmarkDetector(
        timestamp_function=timestamps,
        options_factory=options_factory,
    )

    result = detector.detect(bytes(1_600 * 2))

    assert result.segments == (VADSegment(160, 800), VADSegment(960, 1_600))
    assert seen["config"] == SileroVADConfig()
    assert seen["options"] == {"options": "fixture"}
    assert detector.configuration()["device"] == "cpu"


def test_silero_adapter_surfaces_runtime_failures_cleanly() -> None:
    detector = SileroBenchmarkDetector(
        timestamp_function=lambda _audio, _options: (_ for _ in ()).throw(RuntimeError("bad ONNX")),
        options_factory=lambda _config: object(),
    )

    with pytest.raises(RuntimeError, match="Silero VAD detection failed: bad ONNX"):
        detector.detect(bytes(320 * 2))


def benchmark_sample(sample_id: str, *, expected_speech: bool, category: str) -> BenchmarkSample:
    return BenchmarkSample(
        id=sample_id,
        audio_path=Path("unused.wav"),
        source="microphone",
        category=category,
        reference="speech" if expected_speech else "",
        expected_speech=expected_speech,
        expected_for_reasoning=expected_speech,
    )


def test_vad_aggregate_keeps_short_speech_misses_separate_from_noise_rejection() -> None:
    samples = [
        (
            benchmark_sample("short", expected_speech=True, category="short_utterance"),
            VADResult((), 1, 1),
        ),
        (
            benchmark_sample("noise", expected_speech=False, category="noise"),
            VADResult((), 1, 1),
        ),
    ]

    aggregate = aggregate_vad_metrics(samples)

    assert aggregate["noise_rejection_rate"] == 1.0
    assert aggregate["speech_detection_recall"] == 0.0
    assert aggregate["missed_speech_clips"] == 1
    assert aggregate["false_positive_noise_clips"] == 0


@pytest.mark.parametrize("command", ["vad-compare", "vad-hard-negative"])
def test_vad_compare_cli_exposes_help_without_loading_models(command: str) -> None:
    with pytest.raises(SystemExit, match="0"):
        main([command, "--help"])


def test_runner_emits_per_sample_and_detector_json_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"not used")
    corpus = BenchmarkCorpus(
        manifest_path=tmp_path / "manifest.jsonl",
        root=tmp_path,
        samples=(benchmark_sample("speech", expected_speech=True, category="technical"),),
    )
    corpus = BenchmarkCorpus(
        manifest_path=corpus.manifest_path,
        root=corpus.root,
        samples=(
            BenchmarkSample(
                **{**corpus.samples[0].__dict__, "audio_path": audio},
            ),
        ),
    )

    class Detector:
        def __init__(self, name: str) -> None:
            self.name = name

        def configuration(self) -> dict[str, object]:
            return {"fixture": True}

        def detect(self, _pcm: bytes) -> VADResult:
            return VADResult((VADSegment(0, 160),), 0.01, 1)

    monkeypatch.setattr(
        "meeting_copilot_backend.vad_benchmark._read_wav_pcm", lambda _sample: bytes(320)
    )
    report = VADBenchmarkRunner((Detector("webrtc"), Detector("silero"))).run(corpus)

    assert report["samples"][0]["webrtc"]["detected_speech"] is True
    assert report["detectors"]["silero"]["aggregate"]["true_speech_detections"] == 1


def test_vad_report_refuses_overwrite_without_explicit_flag(tmp_path: Path) -> None:
    output = tmp_path / "vad.json"
    write_vad_report({"benchmark_version": 1}, output, overwrite=False)

    with pytest.raises(FileExistsError, match="Use --overwrite"):
        write_vad_report({"benchmark_version": 2}, output, overwrite=False)

    write_vad_report({"benchmark_version": 2}, output, overwrite=True)
    assert json.loads(output.read_text())["benchmark_version"] == 2


def test_hard_negative_check_reports_expected_speech_and_noise_from_arbitrary_wavs(
    tmp_path: Path,
) -> None:
    speech = tmp_path / "000001_microphone.wav"
    noise = tmp_path / "000004_microphone.wav"
    for path, pcm in ((speech, bytes([1]) * 640), (noise, bytes(640))):
        with wave.open(str(path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(16_000)
            audio_file.writeframes(pcm)

    class FakeSilero:
        name = "silero"

        def configuration(self) -> dict[str, object]:
            return {"fixture": True}

        def detect(self, pcm: bytes) -> VADResult:
            if pcm == bytes([1]) * 640:
                return VADResult((VADSegment(0, 320),), 0.02, 1)
            return VADResult((), 0.02, 1)

    report = run_hard_negative_silero_check([speech], [noise], detector=FakeSilero())

    assert [sample["expected_speech"] for sample in report["samples"]] == [True, False]
    assert all(sample["webrtc_history"] == "passed" for sample in report["samples"])
    assert report["samples"][0]["silero"]["detected_speech"] is True
    assert report["samples"][1]["silero"]["detected_speech"] is False
    assert "WebRTC history: passed" in format_hard_negative_silero_check(report)


def test_hard_negative_check_rejects_non_production_wav_format(tmp_path: Path) -> None:
    invalid = tmp_path / "wrong-rate.wav"
    with wave.open(str(invalid), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(44_100)
        audio_file.writeframes(bytes(640))

    with pytest.raises(ValueError, match="expected 16000 Hz"):
        load_diagnostic_wav(invalid)
