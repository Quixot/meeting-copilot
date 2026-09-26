"""One-time local setup and cold-start diagnosis for embedding models."""

from __future__ import annotations

import argparse
import importlib
import platform
from pathlib import Path
from time import perf_counter

from meeting_copilot_backend.knowledge_config import KnowledgeConfig

DIAGNOSTIC_TEXT = "Meeting Copilot local embedding cold-start diagnostic."


def default_destination(model_id: str) -> Path:
    return Path.home() / ".meeting-copilot" / "models" / model_id.replace("/", "--")


def download_model(model_id: str, destination: Path) -> Path:
    """Download a self-contained Hugging Face snapshot into ``destination``."""
    from huggingface_hub import snapshot_download

    destination = destination.expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=destination)
    return destination.resolve()


def diagnose_model(model_path: Path) -> dict[str, object]:
    """Measure a strictly local SentenceTransformer cold-load sequence.

    Runtime imports stay inside this function so their cost is visible. The
    supplied path is used directly with ``local_files_only=True``; no model ID
    is resolved.
    """
    total_started = perf_counter()

    path_validation_started = perf_counter()
    resolved_path = model_path.expanduser()
    if not resolved_path.is_dir():
        raise FileNotFoundError(
            f"Embedding model path does not exist or is not a directory: {resolved_path}"
        )
    resolved_path = resolved_path.resolve()
    path_validation_ms = _elapsed_ms(path_validation_started)

    import_torch_started = perf_counter()
    torch = importlib.import_module("torch")
    import_torch_ms = _elapsed_ms(import_torch_started)

    import_sentence_transformers_started = perf_counter()
    sentence_transformers = importlib.import_module("sentence_transformers")
    sentence_transformer = sentence_transformers.SentenceTransformer
    import_sentence_transformers_ms = _elapsed_ms(import_sentence_transformers_started)

    cuda_available = torch.cuda.is_available()
    device = "cuda" if cuda_available else "cpu"

    model_construction_started = perf_counter()
    model = sentence_transformer(
        str(resolved_path),
        local_files_only=True,
        device=device,
    )
    model_construction_ms = _elapsed_ms(model_construction_started)

    first_encode_started = perf_counter()
    first_embedding = model.encode(
        [DIAGNOSTIC_TEXT],
        normalize_embeddings=True,
        batch_size=1,
    )
    first_encode_ms = _elapsed_ms(first_encode_started)

    second_encode_started = perf_counter()
    model.encode(
        [DIAGNOSTIC_TEXT],
        normalize_embeddings=True,
        batch_size=1,
    )
    second_encode_ms = _elapsed_ms(second_encode_started)

    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "sentence_transformers_version": sentence_transformers.__version__,
        "torch_device": device,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": cuda_available,
        "model_path": str(resolved_path),
        "model_path_location": _model_path_location(resolved_path),
        "embedding_dimension": len(first_embedding[0]),
        "import_torch_ms": import_torch_ms,
        "import_sentence_transformers_ms": import_sentence_transformers_ms,
        "path_validation_ms": path_validation_ms,
        "model_construction_ms": model_construction_ms,
        "first_encode_ms": first_encode_ms,
        "second_encode_ms": second_encode_ms,
        "total_ms": _elapsed_ms(total_started),
    }


def format_diagnosis(report: dict[str, object]) -> str:
    """Format a compact, stable stdout report for a local diagnosis."""
    field_order = (
        "python_version",
        "torch_version",
        "sentence_transformers_version",
        "torch_device",
        "torch_num_threads",
        "cuda_available",
        "model_path",
        "model_path_location",
        "embedding_dimension",
        "import_torch_ms",
        "import_sentence_transformers_ms",
        "path_validation_ms",
        "model_construction_ms",
        "first_encode_ms",
        "second_encode_ms",
        "total_ms",
    )
    lines = ["Embedding cold-start diagnostic (local-only)"]
    lines.extend(f"{field}={report[field]}" for field in field_order)
    return "\n".join(lines)


def _elapsed_ms(started: float) -> int:
    return round((perf_counter() - started) * 1000)


def _model_path_location(model_path: Path) -> str:
    return "mounted-windows" if model_path.is_relative_to("/mnt") else "native-linux"


def main(argv: list[str] | None = None) -> None:
    config = KnowledgeConfig()
    parser = argparse.ArgumentParser(description="Manage Meeting Copilot local models.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    download = subcommands.add_parser("download", help="Download the embedding model once.")
    download.add_argument("--model-id", default=config.embedding_model)
    download.add_argument("--destination", type=Path)
    diagnose = subcommands.add_parser(
        "diagnose",
        help="Time a local-only embedding model cold-load sequence.",
    )
    diagnose.add_argument("--model-path", required=True, type=Path)
    args = parser.parse_args(argv)

    if args.command == "download":
        destination = args.destination or default_destination(args.model_id)
        downloaded = download_model(args.model_id, destination)
        print(f"Embedding model downloaded to: {downloaded}")
        return

    if args.command == "diagnose":
        print(format_diagnosis(diagnose_model(args.model_path)))


if __name__ == "__main__":
    main()
