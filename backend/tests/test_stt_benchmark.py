from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest

from meeting_copilot_backend.stt_benchmark import (
    BENCHMARK_VERSION,
    BenchmarkCorpus,
    BenchmarkSample,
    STTBenchmarkConfig,
    STTBenchmarkRunner,
    aggregate_metrics,
    analyze_no_speech_prob,
    build_comparison,
    character_error_counts,
    collect_gpu_preflight,
    format_comparison,
    format_gpu_preflight,
    is_noise_hallucination,
    load_comparison_reports,
    load_corpus,
    main,
    percentile,
    technical_term_matches,
    word_error_counts,
    write_report,
)
from meeting_copilot_backend.transcription import (
    BackendTranscription,
    TranscriptionDiagnostics,
)


def write_wav(path: Path, *, frames: int = 16_000) -> None:
    with wave.open(str(path), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16_000)
        audio_file.writeframes(bytes(frames * 2))


def manifest_entry(audio: str = "audio/sample.wav", **overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "sample-1",
        "audio": audio,
        "source": "microphone",
        "category": "technical",
        "reference": "The FastAPI backend owns transaction orchestration.",
        "expected_speech": True,
        "expected_for_reasoning": True,
    }
    entry.update(overrides)
    return entry


def write_manifest(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")
    return manifest


def test_manifest_loads_valid_pcm_wav_with_optional_metadata(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "sample.wav"
    audio.parent.mkdir()
    write_wav(audio)
    manifest = write_manifest(
        tmp_path,
        [
            manifest_entry(
                tags=["clean", "architecture"],
                technical_terms=["FastAPI"],
                notes="Synthetic fixture.",
            )
        ],
    )

    corpus = load_corpus(manifest)

    assert corpus.samples[0].audio_path == audio.resolve()
    assert corpus.samples[0].tags == ("clean", "architecture")
    assert corpus.samples[0].technical_terms == ("FastAPI",)
    assert corpus.samples[0].notes == "Synthetic fixture."


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("{broken}\n", "malformed JSON"),
        (json.dumps({"id": "missing"}) + "\n", "missing required field"),
        (
            json.dumps(manifest_entry(expected_speech="yes")) + "\n",
            "expected_speech must be a boolean",
        ),
    ],
)
def test_manifest_rejects_invalid_rows(tmp_path: Path, contents: str, message: str) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(contents)

    with pytest.raises(ValueError, match=message):
        load_corpus(manifest)


def test_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "sample.wav"
    audio.parent.mkdir()
    write_wav(audio)
    manifest = write_manifest(
        tmp_path,
        [manifest_entry(), manifest_entry(audio="audio/sample.wav")],
    )

    with pytest.raises(ValueError, match="duplicate sample id"):
        load_corpus(manifest)


def test_manifest_rejects_missing_audio_and_path_traversal(tmp_path: Path) -> None:
    missing_manifest = write_manifest(tmp_path, [manifest_entry()])

    with pytest.raises(ValueError, match="audio file does not exist"):
        load_corpus(missing_manifest)

    traversing_manifest = write_manifest(
        tmp_path,
        [manifest_entry(audio="../outside.wav")],
    )
    with pytest.raises(ValueError, match="escapes the corpus root"):
        load_corpus(traversing_manifest)


def test_dry_run_validates_without_constructing_a_transcriber(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = tmp_path / "audio" / "sample.wav"
    audio.parent.mkdir()
    write_wav(audio)
    manifest = write_manifest(tmp_path, [manifest_entry()])

    class UnexpectedRunner:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("Dry run must not construct a transcriber.")

    from meeting_copilot_backend import stt_benchmark

    monkeypatch.setattr(stt_benchmark, "STTBenchmarkRunner", UnexpectedRunner)
    main(
        [
            "run",
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "result.json"),
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert "STT benchmark dry run" in output
    assert "samples: 1" in output


@pytest.mark.parametrize(
    ("reference", "hypothesis", "substitutions", "deletions", "insertions"),
    [
        ("one two", "one two", 0, 0, 0),
        ("one two", "one three", 1, 0, 0),
        ("one", "one two", 0, 0, 1),
        ("one two", "one", 0, 1, 0),
    ],
)
def test_word_error_counts(
    reference: str,
    hypothesis: str,
    substitutions: int,
    deletions: int,
    insertions: int,
) -> None:
    counts = word_error_counts(reference, hypothesis)

    assert (counts.substitutions, counts.deletions, counts.insertions) == (
        substitutions,
        deletions,
        insertions,
    )


def test_character_error_counts_normalizes_case_and_punctuation() -> None:
    assert character_error_counts("FastAPI!", "fast api").rate == pytest.approx(0)
    assert character_error_counts("cat", "cut").rate == pytest.approx(1 / 3)


def test_technical_terms_accept_common_spacing_variants() -> None:
    matches = technical_term_matches(
        ["FastAPI", "pgvector", "PostgreSQL"], "Fast API uses PG vector."
    )

    assert matches == [
        {"term": "FastAPI", "matched": True},
        {"term": "pgvector", "matched": True},
        {"term": "PostgreSQL", "matched": False},
    ]


@pytest.mark.parametrize(
    ("hypothesis", "expected"),
    [
        ("", False),
        ("  ... !!! ", False),
        ("I", False),
        ("okay", True),
        ("okay thank you", True),
    ],
)
def test_noise_hallucination_policy(hypothesis: str, expected: bool) -> None:
    assert is_noise_hallucination(hypothesis) is expected


def sample_report(
    *,
    expected_for_reasoning: bool,
    accepted_for_reasoning: bool,
    expected_speech: bool = True,
    hypothesis: str = "hello",
    rtf: float = 0.1,
    transcription_ms: int = 100,
    audio_duration_seconds: float = 1.0,
) -> dict[str, object]:
    return {
        "expected_for_reasoning": expected_for_reasoning,
        "expected_speech": expected_speech,
        "hypothesis": hypothesis,
        "rtf": rtf,
        "transcription_ms": transcription_ms,
        "audio_duration_seconds": audio_duration_seconds,
        "wer": {
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "reference_units": 1,
            "rate": 0.0,
        }
        if expected_speech
        else None,
        "cer": {
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "reference_units": 1,
            "rate": 0.0,
        }
        if expected_speech
        else None,
        "technical_terms": [],
        "quality_gate": {"accepted_for_reasoning": accepted_for_reasoning},
        "category": "noise" if not expected_speech else "technical",
    }


def test_aggregate_reports_quality_gate_confusion_and_rtf_percentiles() -> None:
    samples = [
        sample_report(expected_for_reasoning=True, accepted_for_reasoning=True, rtf=0.1),
        sample_report(expected_for_reasoning=False, accepted_for_reasoning=False, rtf=0.2),
        sample_report(expected_for_reasoning=False, accepted_for_reasoning=True, rtf=0.3),
        sample_report(expected_for_reasoning=True, accepted_for_reasoning=False, rtf=0.4),
    ]

    aggregate = aggregate_metrics(samples, model_load_ms=25)

    assert aggregate["quality_gate"] == {
        "true_accept": 1,
        "true_reject": 1,
        "false_accept": 1,
        "false_reject": 1,
        "accuracy": 0.5,
        "false_accept_rate": 0.25,
        "false_reject_rate": 0.25,
    }
    assert aggregate["mean_rtf"] == pytest.approx(0.25)
    assert aggregate["median_rtf"] == pytest.approx(0.25)
    assert aggregate["p95_rtf"] == pytest.approx(0.4)
    assert aggregate["model_load_ms"] == 25


def test_noise_hallucinations_are_reported_separately_from_wer() -> None:
    samples = [
        sample_report(
            expected_for_reasoning=False,
            accepted_for_reasoning=False,
            expected_speech=False,
            hypothesis="...",
        ),
        sample_report(
            expected_for_reasoning=False,
            accepted_for_reasoning=False,
            expected_speech=False,
            hypothesis="okay thank you",
        ),
    ]

    aggregate = aggregate_metrics(samples, model_load_ms=1)

    assert aggregate["wer"] is None
    assert aggregate["cer"] is None
    assert aggregate["noise_samples"] == 2
    assert aggregate["noise_hallucinations"] == 1
    assert aggregate["hallucination_rate"] == 0.5


def test_percentile_uses_deterministic_nearest_rank() -> None:
    assert percentile([0.1, 0.2, 0.3, 0.4], 0.95) == 0.4
    assert percentile([], 0.95) is None


class FakeTranscriber:
    def __init__(self, responses: list[BackendTranscription]) -> None:
        self.responses = responses
        self.load_calls = 0
        self.segments = []

    def load(self) -> None:
        self.load_calls += 1

    def transcribe(self, segment):
        self.segments.append(segment)
        return self.responses.pop(0)


def corpus_with_two_samples(tmp_path: Path) -> BenchmarkCorpus:
    audio = tmp_path / "audio"
    audio.mkdir()
    first_audio = audio / "first.wav"
    second_audio = audio / "second.wav"
    write_wav(first_audio)
    write_wav(second_audio)
    return BenchmarkCorpus(
        manifest_path=tmp_path / "manifest.jsonl",
        root=tmp_path,
        samples=(
            BenchmarkSample(
                id="first",
                audio_path=first_audio,
                source="microphone",
                category="technical",
                reference="FastAPI owns validation.",
                expected_speech=True,
                expected_for_reasoning=True,
                technical_terms=("FastAPI",),
            ),
            BenchmarkSample(
                id="second",
                audio_path=second_audio,
                source="system",
                category="filler",
                reference="Okay, thank you.",
                expected_speech=True,
                expected_for_reasoning=False,
            ),
        ),
    )


def test_runner_loads_once_reuses_production_result_shape_and_writes_report(tmp_path: Path) -> None:
    fake = FakeTranscriber(
        [
            BackendTranscription(
                "Fast API owns validation.",
                "en",
                TranscriptionDiagnostics(1, 0.2, -0.5, 1.1),
            ),
            BackendTranscription("Okay, thank you.", "en"),
        ]
    )
    received_configs = []

    def factory(config):
        received_configs.append(config)
        return fake

    report = STTBenchmarkRunner(
        STTBenchmarkConfig(),
        transcriber_factory=factory,
        runtime_metadata_provider=lambda: {"cuda_device_count": 0},
    ).run(corpus_with_two_samples(tmp_path))
    output = tmp_path / "results" / "report.json"
    write_report(report, output, overwrite=False)

    assert fake.load_calls == 1
    assert len(fake.segments) == 2
    assert received_configs[0].model_name == "base.en"
    assert received_configs[0].device == "cpu"
    assert received_configs[0].compute_type == "int8"
    assert report["benchmark_version"] == BENCHMARK_VERSION
    assert report["runtime"] == {"cuda_device_count": 0}
    assert report["samples"][0]["no_speech_prob"] == 0.2
    assert report["samples"][0]["technical_terms"] == [{"term": "FastAPI", "matched": True}]
    assert report["samples"][0]["first_transcription_ms"] is not None
    assert report["samples"][1]["first_transcription_ms"] is None
    assert json.loads(output.read_text())["benchmark_version"] == BENCHMARK_VERSION


def test_report_refuses_overwrite_without_explicit_flag(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    write_report({"benchmark_version": 1}, output, overwrite=False)

    with pytest.raises(FileExistsError, match="Use --overwrite"):
        write_report({"benchmark_version": 2}, output, overwrite=False)

    write_report({"benchmark_version": 2}, output, overwrite=True)
    assert json.loads(output.read_text())["benchmark_version"] == 2


def test_runner_wraps_sample_transcription_failure_with_sample_id(tmp_path: Path) -> None:
    class FailingTranscriber(FakeTranscriber):
        def transcribe(self, segment):
            raise RuntimeError("bad fixture")

    runner = STTBenchmarkRunner(
        STTBenchmarkConfig(),
        transcriber_factory=lambda _config: FailingTranscriber([]),
    )

    with pytest.raises(RuntimeError, match="Benchmark sample 'first' failed"):
        runner.run(corpus_with_two_samples(tmp_path))


def test_benchmark_defaults_match_live_transcription_defaults() -> None:
    config = STTBenchmarkConfig().transcription_config()

    assert config.model_name == "base.en"
    assert config.device == "cpu"
    assert config.compute_type == "int8"
    assert config.language == "en"
    assert config.beam_size == 1
    assert not config.vad_filter
    assert not config.condition_on_previous_text


def test_manifest_rejects_non_production_wav_format(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "wrong-rate.wav"
    audio.parent.mkdir()
    with wave.open(str(audio), "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(8_000)
        audio_file.writeframes(bytes(16_000))
    manifest = write_manifest(tmp_path, [manifest_entry(audio="audio/wrong-rate.wav")])

    with pytest.raises(ValueError, match="mono, 16 kHz, 16-bit PCM"):
        load_corpus(manifest)


class FakeCTranslate2:
    __version__ = "4.5.0"

    @staticmethod
    def get_cuda_device_count() -> int:
        return 1

    @staticmethod
    def get_supported_compute_types(device: str) -> set[str]:
        assert device == "cuda"
        return {"float16", "int8_float16"}


def test_gpu_preflight_uses_ctranslate2_without_loading_whisper() -> None:
    preflight = collect_gpu_preflight(FakeCTranslate2())

    assert preflight.cuda_device_count == 1
    assert preflight.ctranslate2_version == "4.5.0"
    assert set(preflight.supported_compute_types) == {"float16", "int8_float16"}
    assert preflight.error is None


def test_gpu_preflight_reports_a_runtime_failure_cleanly() -> None:
    class BrokenCTranslate2:
        __version__ = "4.5.0"

        @staticmethod
        def get_cuda_device_count() -> int:
            raise RuntimeError("CUDA driver unavailable")

    preflight = collect_gpu_preflight(BrokenCTranslate2())

    assert preflight.cuda_device_count is None
    assert preflight.error is not None
    assert "CUDA driver unavailable" in format_gpu_preflight(preflight)


def comparison_sample(
    sample_id: str,
    *,
    category: str = "technical",
    wer: float | None = 0.5,
    cer: float | None = 0.25,
    expected_speech: bool = True,
    hypothesis: str = "Fast API",
    term_matched: bool = False,
    accepted: bool = True,
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "category": category,
        "expected_speech": expected_speech,
        "hypothesis": hypothesis,
        "wer": None
        if wer is None
        else {
            "substitutions": round(wer * 2),
            "deletions": 0,
            "insertions": 0,
            "reference_units": 2,
            "rate": wer,
        },
        "cer": None
        if cer is None
        else {
            "substitutions": round(cer * 4),
            "deletions": 0,
            "insertions": 0,
            "reference_units": 4,
            "rate": cer,
        },
        "technical_terms": [{"term": "FastAPI", "matched": term_matched}],
        "quality_gate": {"accepted_for_reasoning": accepted},
    }


def comparison_report(
    *,
    model: str = "base.en",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str = "en",
    beam_size: int = 1,
    vad_filter: bool = False,
    sample_ids: tuple[str, ...] = ("technical-1", "noise-1"),
) -> dict[str, object]:
    samples = [
        comparison_sample(sample_ids[0]),
        comparison_sample(
            sample_ids[1],
            category="noise",
            wer=None,
            cer=None,
            expected_speech=False,
            hypothesis="you",
            accepted=False,
        ),
    ]
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "config": {
            "model": model,
            "device": device,
            "compute_type": compute_type,
            "language": language,
            "beam_size": beam_size,
            "condition_on_previous_text": False,
            "vad_filter": vad_filter,
        },
        "corpus": {"sample_count": len(samples)},
        "aggregate": {
            "wer": 0.5,
            "cer": 0.25,
            "technical_term_recall": 0.0,
            "hallucination_rate": 1.0,
            "median_rtf": 0.2,
            "p95_rtf": 0.3,
        },
        "samples": samples,
    }


def test_comparison_accepts_old_reports_without_runtime_metadata_and_reports_deltas() -> None:
    baseline = comparison_report()
    candidate = comparison_report(device="cuda", compute_type="int8_float16")
    candidate["aggregate"] = {
        **candidate["aggregate"],
        "wer": 0.25,
        "technical_term_recall": 1.0,
        "hallucination_rate": 0.0,
        "median_rtf": 0.1,
        "p95_rtf": 0.15,
    }
    candidate["samples"][0]["wer"] = {
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "reference_units": 2,
        "rate": 0.0,
    }
    candidate["samples"][0]["technical_terms"] = [{"term": "FastAPI", "matched": True}]
    candidate["samples"][1]["hypothesis"] = ""

    comparison = build_comparison([baseline, candidate])

    candidate_result = comparison["comparisons"][0]
    assert candidate_result["deltas"]["wer"] == pytest.approx(-0.25)
    assert candidate_result["deltas"]["technical_term_recall"] == pytest.approx(1.0)
    assert candidate_result["sample_changes"][0]["exact_match_gained"] is True
    assert candidate_result["technical_term_changes"] == [
        {"sample_id": "technical-1", "term": "FastAPI", "change": "matched"}
    ]
    assert candidate_result["noise_samples"][0]["candidate_hypothesis"] == ""
    assert "Candidate deltas" in format_comparison(comparison)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sample_ids", ("different", "noise-1"), "sample IDs"),
        ("beam_size", 2, "beam_size"),
        ("language", "fr", "language"),
        ("vad_filter", True, "vad_filter"),
    ],
)
def test_comparison_rejects_incompatible_reports(
    field: str,
    value: object,
    message: str,
) -> None:
    baseline = comparison_report()
    candidate = comparison_report(**{field: value})

    with pytest.raises(ValueError, match=message):
        build_comparison([baseline, candidate])


def test_compare_cli_reads_only_synthetic_json_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(comparison_report()))
    candidate_path.write_text(
        json.dumps(comparison_report(device="cuda", compute_type="int8_float16"))
    )

    main(["compare", str(baseline_path), str(candidate_path)])

    assert "STT benchmark comparison" in capsys.readouterr().out
    reports = load_comparison_reports([baseline_path, candidate_path])
    assert "runtime" not in reports[0]


def test_no_speech_analysis_keeps_speech_and_noise_diagnostics_separate() -> None:
    report = comparison_report()
    report["samples"][0]["no_speech_prob"] = 0.1
    report["samples"][1]["no_speech_prob"] = 0.9

    analysis = analyze_no_speech_prob(report)

    assert analysis["speech"] == {"count": 1, "min": 0.1, "median": 0.1, "max": 0.1}
    assert analysis["noise"] == {"count": 1, "min": 0.9, "median": 0.9, "max": 0.9}


@pytest.mark.parametrize("command", ["gpu-check", "compare", "no-speech-analysis"])
def test_new_benchmark_subcommands_expose_help(command: str) -> None:
    with pytest.raises(SystemExit, match="0"):
        main([command, "--help"])


@pytest.mark.parametrize(
    ("expected_speech", "reference", "expected_reference"),
    [
        (False, "", ""),
        (False, "   ", ""),
        (True, "A meaningful spoken reference.", "A meaningful spoken reference."),
    ],
)
def test_manifest_allows_empty_reference_only_for_non_speech_samples(
    tmp_path: Path,
    expected_speech: bool,
    reference: str,
    expected_reference: str,
) -> None:
    audio = tmp_path / "audio" / "sample.wav"
    audio.parent.mkdir()
    write_wav(audio)
    manifest = write_manifest(
        tmp_path,
        [
            manifest_entry(
                reference=reference,
                expected_speech=expected_speech,
                expected_for_reasoning=expected_speech,
            )
        ],
    )

    corpus = load_corpus(manifest)

    assert corpus.samples[0].reference == expected_reference


def test_manifest_rejects_empty_reference_for_expected_speech(tmp_path: Path) -> None:
    audio = tmp_path / "audio" / "sample.wav"
    audio.parent.mkdir()
    write_wav(audio)
    manifest = write_manifest(tmp_path, [manifest_entry(reference="")])

    with pytest.raises(ValueError, match="reference must be non-empty"):
        load_corpus(manifest)


@pytest.mark.parametrize("reference", [None, 42, []])
def test_manifest_rejects_non_string_reference(tmp_path: Path, reference: object) -> None:
    audio = tmp_path / "audio" / "sample.wav"
    audio.parent.mkdir()
    write_wav(audio)
    manifest = write_manifest(
        tmp_path,
        [
            manifest_entry(
                reference=reference,
                expected_speech=False,
                expected_for_reasoning=False,
            )
        ],
    )

    with pytest.raises(ValueError, match="reference must be a string"):
        load_corpus(manifest)
