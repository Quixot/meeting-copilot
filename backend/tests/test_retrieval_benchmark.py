import csv
import json
from pathlib import Path
from uuid import UUID

import pytest

from meeting_copilot_backend.embedding_profiles import BGE_PROFILE
from meeting_copilot_backend.embeddings import QUERY_PREFIX, EmbeddingService
from meeting_copilot_backend.knowledge_models import DocumentChunk
from meeting_copilot_backend.knowledge_schemas import SearchResult
from meeting_copilot_backend.retrieval import RetrievalService
from meeting_copilot_backend.retrieval_benchmark import (
    SCORE_SEMANTICS,
    QueryPair,
    aggregate,
    format_report,
    load_manifest,
    measure_query,
    run_queries,
    save_report,
    verify_corpus,
)


def pair(identifier: str = "Q1", expected: str | None = "expected.txt") -> QueryPair:
    return QueryPair(query_id=identifier, expected_document=expected, en="EN query", ru="RU query")


def result(filename: str, similarity: float) -> SearchResult:
    return SearchResult(
        document_id=UUID(int=1),
        filename=filename,
        chunk_id=UUID(int=2),
        chunk_index=0,
        page_number=None,
        section=None,
        text="synthetic",
        similarity=similarity,
    )


def rows(negative_score: float = 0.4) -> list[dict[str, object]]:
    return [
        measure_query(pair(), "en", [result("expected.txt", 0.8)]),
        measure_query(pair(), "ru", [result("other.txt", 0.9), result("expected.txt", 0.6)]),
        measure_query(pair("Q2", None), "en", [result("other.txt", negative_score)]),
        measure_query(pair("Q2", None), "ru", [result("other.txt", negative_score)]),
    ]


def test_tracked_manifest_has_exact_14_pairs_and_12_documents() -> None:
    manifest = Path(__file__).parents[1] / "data/retrieval_benchmark/manifest.jsonl"
    pairs = load_manifest(manifest)
    assert [item.query_id for item in pairs] == [f"Q{number:02}" for number in range(1, 15)]
    assert len({item.expected_document for item in pairs if item.expected_document}) == 12
    assert all(item.expected_document is None for item in pairs[-2:])
    assert pairs[0].ru == "Где хранятся постоянные данные приложения?"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json",
        '{"query_id":"Q1","en":"x","ru":"y"}',
        '{"query_id":"Q1","en":" ","ru":"y","expected_document":null}',
        '{"query_id":"Q1","en":"x","ru":"y","expected_document":""}',
    ],
)
def test_invalid_manifest_is_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(path)


def test_duplicate_manifest_ids_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(pair().model_dump_json() + "\n" + pair().model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate query_id"):
        load_manifest(path)


def test_matching_is_by_document_filename_and_first_matching_chunk() -> None:
    row = measure_query(
        pair(),
        "en",
        [result("other.txt", 0.9), result("expected.txt", 0.8), result("expected.txt", 0.7)],
    )
    assert row["expected_at_rank_1"] is False
    assert row["expected_in_top_3"] is True
    assert row["expected_rank"] == 2
    assert row["score_of_expected_document"] == 0.8
    assert row["rank_1_similarity"] == 0.9
    assert "rank_1_distance" not in row
    assert SCORE_SEMANTICS == "cosine_similarity = 1 - cosine_distance; higher is better"


def test_negative_expected_is_null_not_a_false_positive_accuracy() -> None:
    row = measure_query(pair(expected=None), "ru", [result("other.txt", 0.75)])
    assert row["expected_at_rank_1"] is None
    assert row["expected_in_top_3"] is None
    assert row["score_of_expected_document"] is None


def test_en_ru_metrics_pair_consistency_and_separated_threshold() -> None:
    metrics = aggregate(rows())
    assert metrics["languages"]["en"]["top_1_accuracy"] == 1
    assert metrics["languages"]["ru"]["top_1_accuracy"] == 0
    assert metrics["languages"]["ru"]["top_3_recall"] == 1
    assert metrics["languages"]["ru"]["mean_rank_found_in_top_3"] == 2
    assert metrics["languages"]["ru"]["median_relevant_similarity"] == 0.6
    assert metrics["pair_consistency"] == {"both_top_1": 0, "both_top_3": 1}
    analysis = metrics["threshold_analysis"]
    assert analysis["separation_margin"] == pytest.approx(0.2)
    assert analysis["experimental_candidate_threshold"] == pytest.approx(0.5)
    assert analysis["report_only"] is True


@pytest.mark.parametrize("negative_score", [0.6, 0.7])
def test_overlapping_or_touching_scores_produce_no_threshold(negative_score: float) -> None:
    analysis = aggregate(rows(negative_score))["threshold_analysis"]
    assert analysis["observed_scores_separated"] is False
    assert analysis["experimental_candidate_threshold"] is None


def test_misses_stay_in_recall_denominator_and_block_threshold_recommendation() -> None:
    values = rows()
    values.extend(
        [
            measure_query(pair("Q3"), "en", []),
            measure_query(pair("Q3"), "ru", []),
        ]
    )
    metrics = aggregate(values)
    assert metrics["languages"]["en"]["top_1_accuracy"] == 0.5
    assert metrics["languages"]["ru"]["top_3_recall"] == 0.5
    assert metrics["pair_consistency"]["both_top_3"] == 0.5
    assert metrics["threshold_analysis"]["experimental_candidate_threshold"] is None


@pytest.mark.parametrize(
    "documents",
    [
        [],
        [{"filename": "other.txt", "chunk_count": 1}],
        [{"filename": "expected.txt", "chunk_count": 0}],
        [{"filename": "expected.txt", "chunk_count": 1}] * 2,
        [
            {"filename": "expected.txt", "chunk_count": 1},
            {"filename": "other.txt", "chunk_count": 1},
        ],
    ],
)
def test_missing_duplicate_unindexed_or_contaminated_corpus_fails(documents: list[dict]) -> None:
    with pytest.raises(ValueError):
        verify_corpus(documents, [pair()])


def test_ready_exact_corpus_accepted_without_modification() -> None:
    documents = [{"filename": "expected.txt", "chunk_count": 1}]
    verify_corpus(documents, [pair(), pair("Q2", None)])
    assert documents == [{"filename": "expected.txt", "chunk_count": 1}]


@pytest.mark.anyio
async def test_queries_are_independent_calls_to_production_search_interface() -> None:
    calls = []
    session = object()

    class FakeRetrieval:
        async def search(
            self, query: str, limit: int, current_session: object
        ) -> list[SearchResult]:
            calls.append((query, limit, current_session))
            return [result("expected.txt", 0.7)]

    measured = await run_queries([pair()], FakeRetrieval(), session)
    assert calls == [("EN query", 3, session), ("RU query", 3, session)]
    assert [row["language"] for row in measured] == ["en", "ru"]
    assert all(row["expected_at_rank_1"] for row in measured)


@pytest.mark.anyio
async def test_production_prefix_distance_conversion_and_query_order_are_reused() -> None:
    encoded: list[str] = []
    statements: list[str] = []

    class FakeEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            encoded.extend(texts)
            return [[1.0] + [0.0] * 383 for _ in texts]

    chunk = DocumentChunk(
        id=UUID(int=2),
        document_id=UUID(int=1),
        chunk_index=0,
        page_number=None,
        section=None,
        text="synthetic",
    )

    class FakeSession:
        async def scalar(self, statement: object) -> None:
            return None

        async def execute(self, statement: object) -> list[tuple[object, str, float]]:
            statements.append(str(statement))
            return [(chunk, "expected.txt", 0.25)]  # Production SQL returns distance.

    service = RetrievalService(EmbeddingService(FakeEmbedder(), BGE_PROFILE))
    measured = await run_queries([pair()], service, FakeSession())
    assert encoded == [QUERY_PREFIX + "EN query", QUERY_PREFIX + "RU query"]
    assert all(row["rank_1_similarity"] == 0.75 for row in measured)
    assert all("<=>" in statement for statement in statements)
    assert all(
        "ORDER BY" in statement
        and "document_chunks.document_id, document_chunks.chunk_index" in statement
        for statement in statements
    )


def test_json_csv_markdown_output_and_no_overwrite(tmp_path: Path) -> None:
    report = {
        "configuration": {"score_semantics": SCORE_SEMANTICS},
        "queries": rows(),
        "metrics": aggregate(rows()),
    }
    save_report(report, tmp_path)
    path = tmp_path / "bge-small-en-v1.5_results.json"
    assert json.loads(path.read_text())["queries"][1]["expected_rank"] == 2
    with (tmp_path / "bge-small-en-v1.5_results.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 4
    markdown = format_report(report)
    assert "RU metrics" in markdown
    assert "experimental candidate" in markdown
    assert "not a production recommendation" in markdown
    with pytest.raises(FileExistsError):
        save_report(report, tmp_path)
