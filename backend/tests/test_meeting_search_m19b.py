"""Deterministic checks for evaluation-only semantic meeting search."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from meeting_copilot_backend import main
from meeting_copilot_backend.meeting_artifacts import (
    ArtifactActionItem,
    ArtifactTextItem,
    MeetingArtifact,
)
from meeting_copilot_backend.meeting_history import MeetingDetail, MeetingTranscriptEntry
from meeting_copilot_backend.meeting_search_m19b import (
    MeetingChunk,
    build_chunks,
    embed_passages,
    embed_query,
    evaluate,
    normalized,
    rank_semantic,
    rrf,
    validate_manifest,
)


class FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[3.0, 4.0] for _ in texts]


def detail() -> MeetingDetail:
    now = datetime.now(timezone.utc)
    return MeetingDetail(
        id=uuid4(),
        started_at=now,
        ended_at=now,
        title="Example",
        artifact_status="ready",
        transcript=[
            MeetingTranscriptEntry(sequence=0, source="microphone", text="Unique spoken detail."),
            MeetingTranscriptEntry(sequence=1, source="system", text="Another fact."),
        ],
        artifact=MeetingArtifact(
            summary="Product release plan.",
            decisions=[ArtifactTextItem(text="Ship a small rollout.")],
            action_items=[ArtifactActionItem(text="Check rollout.", owner="Ava", due="Friday")],
            unresolved_questions=[ArtifactTextItem(text="Who approves rollback?")],
        ),
    )


def test_e5_prefixes_and_normalized_vectors() -> None:
    encoder = FakeEncoder()
    chunks = [MeetingChunk("A", "A:0", "artifact", "Product release plan")]
    assert embed_passages(encoder, chunks) == [[0.6, 0.8]]
    assert embed_query(encoder, "rollout") == [0.6, 0.8]
    assert encoder.calls == [["passage: Product release plan"], ["query: rollout"]]
    with pytest.raises(ValueError, match="nonzero"):
        normalized([0.0, 0.0])


def test_chunk_boundaries_are_deterministic_and_persisted_fields_only() -> None:
    item = detail()
    artifact = build_chunks("M", item, "artifact")
    chunked = build_chunks("M", item, "chunked")
    assert chunked == build_chunks("M", item, "chunked")
    assert len(artifact) == 1
    assert "Unique spoken detail" not in artifact[0].text
    assert [chunk.chunk_id for chunk in chunked] == [
        "M:artifact:0:0",
        "M:artifact:1:0",
        "M:artifact:2:0",
        "M:artifact:3:0",
        "M:transcript:0:0",
        "M:transcript:1:0",
    ]
    assert chunked[-2].text == "Unique spoken detail."
    assert "Owner: Ava" in chunked[2].text and "Due: Friday" in chunked[2].text
    item.transcript[0].text = "x" * 901
    windows = [
        chunk
        for chunk in build_chunks("M", item, "chunked")
        if chunk.chunk_id.startswith("M:transcript:0:")
    ]
    assert [len(chunk.text) for chunk in windows] == [400, 400, 101]


def test_chunk_collapse_deduplicates_and_orders_deterministically() -> None:
    chunks = [
        MeetingChunk("B", "B:2", "transcript", "b"),
        MeetingChunk("A", "A:2", "transcript", "a"),
        MeetingChunk("A", "A:1", "artifact", "a"),
        MeetingChunk("C", "C:1", "artifact", "c"),
    ]
    ranked = rank_semantic([1.0, 0.0], chunks, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert [hit.meeting_key for hit in ranked] == ["A", "B", "C"]
    assert ranked[0].chunk_id == "A:1"


def test_semantic_paraphrase_with_fake_embeddings() -> None:
    chunks = [
        MeetingChunk("ledger", "ledger:0", "artifact", "safe schema change"),
        MeetingChunk("upload", "upload:0", "artifact", "object storage"),
    ]
    assert rank_semantic([0.9, 0.1], chunks, [[1.0, 0.0], [0.0, 1.0]])[0].meeting_key == ("ledger")


def test_rrf_handles_duplicates_and_fixed_rank_ties() -> None:
    rows = rrf(["exact", "shared", "shared"], ["shared", "concept", "concept"])
    assert [row["meeting_key"] for row in rows] == ["shared", "exact", "concept"]
    assert rows[0]["lexical_rank"] == 2 and rows[0]["semantic_rank"] == 1
    assert len(rows) == 3


def test_frozen_manifest_and_sha() -> None:
    manifest = validate_manifest()
    assert manifest["meeting_count"] == 32
    assert manifest["query_count"] == 54
    assert len(manifest["dataset_sha256"]) == 64


def test_manifest_rejects_changed_frozen_source(monkeypatch, tmp_path) -> None:
    from meeting_copilot_backend import meeting_search_m19b

    manifest = validate_manifest()
    manifest["source_sha256"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(meeting_search_m19b, "MANIFEST_PATH", path)
    with pytest.raises(ValueError, match="changed after freeze"):
        validate_manifest()


@pytest.mark.anyio
async def test_evaluation_rejects_normal_dev_db_before_engine(monkeypatch) -> None:
    def forbidden_engine(*args, **kwargs):
        raise AssertionError("engine must not be created")

    monkeypatch.setattr(
        "meeting_copilot_backend.meeting_search_m19b.create_async_engine", forbidden_engine
    )
    with pytest.raises(ValueError, match=r"\*_test"):
        await evaluate("postgresql+asyncpg://localhost/meeting_copilot")


def test_production_search_route_remains_lexical() -> None:
    routes = [route for route in main.app.routes if route.path == "/api/meetings/search"]
    assert len(routes) == 1
    assert "search_meetings" in routes[0].endpoint.__code__.co_names
    assert "meeting_search_m19b" not in routes[0].endpoint.__code__.co_names
    assert Path(main.__file__).exists()
