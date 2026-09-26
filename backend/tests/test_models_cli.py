import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from meeting_copilot_backend import models_cli


def test_download_model_uses_snapshot_download_into_destination(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, Path]] = []

    def snapshot_download(*, repo_id: str, local_dir: Path) -> None:
        calls.append((repo_id, local_dir))

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download)
    )
    destination = tmp_path / "models" / "bge"

    result = models_cli.download_model("BAAI/bge-small-en-v1.5", destination)

    assert calls == [("BAAI/bge-small-en-v1.5", destination)]
    assert result == destination.resolve()
    assert destination.is_dir()


def test_main_uses_optional_destination(monkeypatch, tmp_path: Path, capsys) -> None:
    calls: list[tuple[str, Path]] = []

    def download(model_id: str, destination: Path) -> Path:
        calls.append((model_id, destination))
        return destination

    monkeypatch.setattr(models_cli, "download_model", download)
    destination = tmp_path / "local-model"

    models_cli.main(
        [
            "download",
            "--model-id",
            "example/model",
            "--destination",
            str(destination),
        ]
    )

    assert calls == [("example/model", destination)]
    assert str(destination) in capsys.readouterr().out


def test_default_destination_is_generic_and_model_specific() -> None:
    destination = models_cli.default_destination("BAAI/bge-small-en-v1.5")

    assert destination.name == "BAAI--bge-small-en-v1.5"
    assert ".meeting-copilot" in destination.parts


_TIMING_FIELDS = (
    "import_torch_ms",
    "import_sentence_transformers_ms",
    "path_validation_ms",
    "model_construction_ms",
    "first_encode_ms",
    "second_encode_ms",
    "total_ms",
)


def test_diagnose_model_times_local_only_load_without_real_ml_imports(
    monkeypatch,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    calls: list[tuple[str, bool, str]] = []

    class FakeModel:
        def encode(self, *_args, **_kwargs) -> list[list[float]]:
            return [[0.0] * 384]

    def sentence_transformer(
        path: str,
        *,
        local_files_only: bool,
        device: str,
    ) -> FakeModel:
        calls.append((path, local_files_only, device))
        return FakeModel()

    fake_torch = SimpleNamespace(
        __version__="fake-torch",
        cuda=SimpleNamespace(is_available=lambda: False),
        get_num_threads=lambda: 4,
    )
    fake_sentence_transformers = SimpleNamespace(
        __version__="fake-sentence-transformers",
        SentenceTransformer=sentence_transformer,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence_transformers)

    report = models_cli.diagnose_model(model_path)

    assert calls == [(str(model_path.resolve()), True, "cpu")]
    assert report["embedding_dimension"] == 384
    assert report["model_path_location"] == "native-linux"
    assert report["torch_num_threads"] == 4
    assert all(report[field] >= 0 for field in _TIMING_FIELDS)
    formatted = models_cli.format_diagnosis(report)
    assert "Embedding cold-start diagnostic (local-only)" in formatted
    assert "embedding_dimension=384" in formatted


def test_diagnose_model_rejects_a_missing_local_path(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing-model"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        models_cli.diagnose_model(missing_path)


def test_main_runs_diagnose_with_its_required_local_path(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    report = {
        "python_version": "3.13.9",
        "torch_version": "fake-torch",
        "sentence_transformers_version": "fake-sentence-transformers",
        "torch_device": "cpu",
        "torch_num_threads": 4,
        "cuda_available": False,
        "model_path": str(tmp_path),
        "model_path_location": "native-linux",
        "embedding_dimension": 384,
        **{field: 1 for field in _TIMING_FIELDS},
    }
    calls: list[Path] = []

    def diagnose(path: Path) -> dict[str, object]:
        calls.append(path)
        return report

    monkeypatch.setattr(models_cli, "diagnose_model", diagnose)

    models_cli.main(["diagnose", "--model-path", str(tmp_path)])

    assert calls == [tmp_path]
    assert "total_ms=1" in capsys.readouterr().out
