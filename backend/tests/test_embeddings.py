import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from meeting_copilot_backend.embeddings import EmbeddingService, SentenceTransformerEmbedder
from meeting_copilot_backend.knowledge_config import KnowledgeConfig, _environment_flag


class FakeArray:
    def __init__(self, values: list[list[float]]) -> None:
        self._values = values

    def tolist(self) -> list[list[float]]:
        return self._values


class FakeModel:
    def __init__(self) -> None:
        self.encode_calls: list[tuple[list[str], bool, int]] = []

    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
        batch_size: int,
        prompt: str,
    ) -> FakeArray:
        self.encode_calls.append((texts, normalize_embeddings, batch_size))
        assert prompt == ""
        return FakeArray([[1.0] + [0.0] * 383 for _ in texts])


@pytest.fixture
def sentence_transformer(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[str, bool]], FakeModel]:
    calls: list[tuple[str, bool]] = []
    model = FakeModel()

    def construct(path: str, *, local_files_only: bool) -> FakeModel:
        calls.append((path, local_files_only))
        return model

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=construct)
    )
    return calls, model


def test_local_path_loads_without_model_id_resolution(
    tmp_path: Path,
    sentence_transformer: tuple[list[tuple[str, bool]], FakeModel],
) -> None:
    calls, model = sentence_transformer
    local_model = tmp_path / "model"
    local_model.mkdir()
    embedder = SentenceTransformerEmbedder(
        KnowledgeConfig(embedding_model="BAAI/bge-small-en-v1.5", embedding_model_path=local_model)
    )

    assert embedder.embed(["document"]) == [[1.0] + [0.0] * 383]
    assert calls == [(str(local_model), True)]
    assert model.encode_calls == [([""], True, 1), (["document"], True, 32)]


def test_model_id_fallback_allows_normal_bootstrap(
    sentence_transformer: tuple[list[tuple[str, bool]], FakeModel],
) -> None:
    calls, _ = sentence_transformer
    embedder = SentenceTransformerEmbedder(
        KnowledgeConfig(embedding_model="BAAI/bge-small-en-v1.5", embedding_model_local_only=False)
    )

    embedder.embed(["document"])

    assert calls == [("BAAI/bge-small-en-v1.5", False)]


def test_local_only_missing_directory_fails_clearly(tmp_path: Path) -> None:
    embedder = SentenceTransformerEmbedder(
        KnowledgeConfig(embedding_model_path=tmp_path / "missing", embedding_model_local_only=True)
    )

    with pytest.raises(FileNotFoundError, match="Configured embedding model directory"):
        embedder.embed(["document"])


def test_local_only_model_id_has_no_network_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, bool]] = []

    def construct(path: str, *, local_files_only: bool) -> object:
        calls.append((path, local_files_only))
        raise OSError("cache miss")

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=construct)
    )
    embedder = SentenceTransformerEmbedder(
        KnowledgeConfig(embedding_model="BAAI/bge-small-en-v1.5", embedding_model_local_only=True)
    )

    with pytest.raises(RuntimeError, match="could not be loaded locally"):
        embedder.embed(["document"])
    assert calls == [("BAAI/bge-small-en-v1.5", True)]


@pytest.mark.anyio
async def test_embedding_service_loads_the_singleton_once_under_concurrency(
    sentence_transformer: tuple[list[tuple[str, bool]], FakeModel],
) -> None:
    calls, _ = sentence_transformer
    service = EmbeddingService(
        SentenceTransformerEmbedder(
            KnowledgeConfig(
                embedding_model="BAAI/bge-small-en-v1.5", embedding_model_local_only=False
            )
        )
    )

    results = await asyncio.gather(service.embed(["one"]), service.embed(["two"]))

    assert results == [[[1.0] + [0.0] * 383], [[1.0] + [0.0] * 383]]
    assert calls == [("BAAI/bge-small-en-v1.5", False)]


@pytest.mark.anyio
async def test_embedding_service_warmup_reuses_the_loaded_model(
    sentence_transformer: tuple[list[tuple[str, bool]], FakeModel],
) -> None:
    calls, model = sentence_transformer
    service = EmbeddingService(
        SentenceTransformerEmbedder(
            KnowledgeConfig(
                embedding_model="BAAI/bge-small-en-v1.5", embedding_model_local_only=False
            )
        )
    )

    await service.warmup()
    await service.embed(["document"])

    assert calls == [("BAAI/bge-small-en-v1.5", False)]
    assert model.encode_calls == [([""], True, 1), ([""], True, 32), (["document"], True, 32)]


@pytest.mark.anyio
async def test_warmup_and_first_request_share_one_singleton_load(
    sentence_transformer: tuple[list[tuple[str, bool]], FakeModel],
) -> None:
    calls, _ = sentence_transformer
    service = EmbeddingService(
        SentenceTransformerEmbedder(
            KnowledgeConfig(
                embedding_model="BAAI/bge-small-en-v1.5", embedding_model_local_only=False
            )
        )
    )

    await asyncio.gather(service.warmup(), service.embed(["document"]))

    assert calls == [("BAAI/bge-small-en-v1.5", False)]


def test_embedding_warmup_setting_defaults_to_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EMBEDDING_WARMUP_ON_STARTUP", raising=False)

    assert KnowledgeConfig().embedding_warmup_on_startup is False


def test_embedding_warmup_setting_parses_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_WARMUP_ON_STARTUP", "true")

    assert _environment_flag("EMBEDDING_WARMUP_ON_STARTUP") is True
