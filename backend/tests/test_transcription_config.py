from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from meeting_copilot_backend import stt_benchmark
from meeting_copilot_backend.speech_segmentation import CompletedSpeechSegment
from meeting_copilot_backend.transcription import (
    FasterWhisperBackend,
    TranscriptionConfig,
)


def test_cpu_profile_is_the_portable_default() -> None:
    config = TranscriptionConfig.from_environment({})

    assert config == TranscriptionConfig()


def test_cuda_profile_selects_the_benchmark_chosen_model() -> None:
    config = TranscriptionConfig.from_environment({"STT_PROFILE": "cuda"})

    assert config.model_name == "distil-large-v3.5"
    assert config.device == "cuda"
    assert config.compute_type == "int8_float16"
    assert config.language == "en"
    assert config.beam_size == 1
    assert config.vad_filter is False
    assert config.condition_on_previous_text is False


def test_explicit_overrides_are_applied_without_hardware_detection() -> None:
    config = TranscriptionConfig.from_environment(
        {
            "STT_PROFILE": "cuda",
            "STT_MODEL": "custom-model",
            "STT_DEVICE": "cpu",
            "STT_COMPUTE_TYPE": "int8",
            "STT_BEAM_SIZE": "2",
            "STT_HOTWORDS": "FastAPI PostgreSQL",
        }
    )

    assert config.model_name == "custom-model"
    assert config.device == "cpu"
    assert config.compute_type == "int8"
    assert config.beam_size == 2
    assert config.hotwords == "FastAPI PostgreSQL"


@pytest.mark.parametrize("hotwords", ["", "   ", "Alembic pgvector FastAPI"])
def test_experimental_russian_profile_is_explicit(hotwords: str) -> None:
    config = TranscriptionConfig.from_environment(
        {"STT_PROFILE": "cuda_ru", "STT_HOTWORDS": hotwords}
    )

    assert config == TranscriptionConfig(
        model_name="large-v3-turbo",
        language="ru",
        device="cuda",
        compute_type="int8_float16",
        hotwords=hotwords.strip() or None,
    )


def test_russian_profile_does_not_fall_back_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FasterWhisperBackend(TranscriptionConfig.from_environment({"STT_PROFILE": "cuda_ru"}))
    monkeypatch.setattr(
        stt_benchmark,
        "collect_gpu_preflight",
        lambda: stt_benchmark.GPUPreflight("x", "x", 0, (), None),
    )
    with pytest.raises(RuntimeError, match="no CUDA devices"):
        backend._validate_runtime()
    assert backend._config.device == "cuda"


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"STT_PROFILE": "automatic"}, "STT_PROFILE"),
        ({"STT_DEVICE": "metal"}, "STT_DEVICE"),
        ({"STT_BEAM_SIZE": "zero"}, "STT_BEAM_SIZE"),
    ],
)
def test_invalid_stt_configuration_is_rejected(environment: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TranscriptionConfig.from_environment(environment)


def test_cuda_preflight_rejects_no_visible_device(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FasterWhisperBackend(TranscriptionConfig.from_environment({"STT_PROFILE": "cuda"}))
    monkeypatch.setattr(
        stt_benchmark,
        "collect_gpu_preflight",
        lambda: stt_benchmark.GPUPreflight("x", "x", 0, (), None),
    )

    with pytest.raises(RuntimeError, match="no CUDA devices"):
        backend._validate_runtime()


def test_cuda_preflight_rejects_unsupported_compute_type(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FasterWhisperBackend(TranscriptionConfig.from_environment({"STT_PROFILE": "cuda"}))
    monkeypatch.setattr(
        stt_benchmark,
        "collect_gpu_preflight",
        lambda: stt_benchmark.GPUPreflight("x", "x", 1, ("float16",), None),
    )

    with pytest.raises(RuntimeError, match="compute type is unsupported"):
        backend._validate_runtime()


def test_configured_values_reach_whisper_model_without_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str]] = []

    class FakeWhisperModel:
        def __init__(self, model_name: str, *, device: str, compute_type: str) -> None:
            calls.append((model_name, device, compute_type))

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisperModel)
    )
    config = TranscriptionConfig(model_name="fixture", device="cpu", compute_type="int8")
    backend = FasterWhisperBackend(config)

    backend.load()
    backend.load()

    assert calls == [("fixture", "cpu", "int8")]


def test_model_initialization_failure_includes_selected_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingWhisperModel:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("native runtime missing")

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FailingWhisperModel)
    )
    backend = FasterWhisperBackend(TranscriptionConfig(model_name="fixture"))

    with pytest.raises(RuntimeError, match="model=fixture, device=cpu, compute_type=int8"):
        backend.load()

    assert backend._model is None


def test_hotwords_are_forwarded_only_when_explicitly_requested() -> None:
    calls: list[dict[str, object]] = []

    class FakeModel:
        def transcribe(self, _audio: object, **options: object) -> tuple[list[object], object]:
            calls.append(options)
            return [], SimpleNamespace(language="en")

    segment = CompletedSpeechSegment("microphone", (bytes(640),), 20)
    backend = FasterWhisperBackend(TranscriptionConfig(hotwords="FastAPI PostgreSQL"))
    backend._model = FakeModel()
    backend.transcribe(segment)

    default_backend = FasterWhisperBackend()
    default_backend._model = FakeModel()
    default_backend.transcribe(segment)

    assert calls[0]["hotwords"] == "FastAPI PostgreSQL"
    assert "hotwords" not in calls[1]


@pytest.mark.parametrize("hotwords", ["", "Alembic pgvector FastAPI"])
def test_russian_decode_options_reach_model(hotwords: str) -> None:
    calls: list[dict[str, object]] = []

    class FakeModel:
        def transcribe(self, _audio: object, **options: object) -> tuple[list[object], object]:
            calls.append(options)
            return [], SimpleNamespace(language="ru")

    config = TranscriptionConfig.from_environment(
        {"STT_PROFILE": "cuda_ru", "STT_HOTWORDS": hotwords}
    )
    backend = FasterWhisperBackend(config)
    backend._model = FakeModel()
    backend.transcribe(CompletedSpeechSegment("microphone", (bytes(640),), 20))

    assert calls[0]["language"] == "ru"
    assert calls[0]["beam_size"] == 1
    assert calls[0]["vad_filter"] is False
    assert calls[0]["condition_on_previous_text"] is False
    assert calls[0].get("hotwords") == (hotwords or None)
    assert "initial_prompt" not in calls[0]
