import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from meeting_copilot_backend import retrieval_comparison as comparison
from meeting_copilot_backend.retrieval_benchmark import QueryPair


def pairs() -> list[QueryPair]:
    return [
        QueryPair(query_id="Q1", expected_document="d.txt", en="English", ru="Русский"),
        QueryPair(query_id="Q2", expected_document=None, en="Unknown", ru="Неизвестно"),
    ]


class FakeEncoder:
    def __init__(self, policy: comparison.EncodingPolicy) -> None:
        self.calls: list[list[str]] = []
        self.mapping = {
            policy.document_prefix + name: vector
            for name, vector in zip("abcd", [[1, 0], [0.8, 0.2], [0.5, 0.5], [0, 1]], strict=True)
        }
        self.mapping.update(
            {
                policy.query_prefix + text: [0, 1] if text == "English" else [1, 0]
                for text in ["English", "Русский", "Unknown", "Неизвестно"]
            }
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [self.mapping[text] for text in texts]


def report(policy: comparison.EncodingPolicy = comparison.POLICIES[0]) -> dict[str, object]:
    docs = [comparison.CorpusDocument(f"{name}.txt", name, f"hash-{name}") for name in "abcd"]
    return comparison.run_model(policy, FakeEncoder(policy), docs, pairs(), "manifest-hash")


def test_full_rank_outside_top_three_reciprocal_rank_and_actual_dimension() -> None:
    measured = report()
    row = measured["queries"][1]
    assert row["expected_rank"] == 4
    assert row["expected_in_top_3"] is False
    assert row["expected_at_rank_1"] is False
    assert row["reciprocal_rank"] == 0.25
    assert row["score_of_expected_document"] == 0
    assert len(row["full_ranking"]) == 4
    assert measured["configuration"]["dimensions"] == 2  # Not assumed to be 384.
    assert measured["metrics"]["languages"]["en"]["top_1_accuracy"] == 1
    ru = measured["metrics"]["languages"]["ru"]
    assert ru["mean_expected_rank"] == 4
    assert ru["median_expected_rank"] == 4
    assert ru["mrr"] == 0.25
    assert ru["mean_relevant_similarity"] == 0
    assert measured["metrics"]["pair_consistency"]["mean_absolute_rank_difference"] == 3
    assert measured["metrics"]["pair_consistency"]["both_top_3"] == 0


def test_mrr_averages_reciprocal_ranks_not_reciprocal_mean_rank() -> None:
    measured = report()
    rows = measured["queries"][:2]
    more = deepcopy(rows)
    for row in more:
        row.update(
            query_id="Q3",
            expected_rank=2,
            reciprocal_rank=0.5,
            expected_at_rank_1=False,
            expected_in_top_3=True,
        )
    metrics = comparison.aggregate_full(rows + more)
    assert metrics["languages"]["ru"]["mrr"] == 0.375
    assert metrics["languages"]["ru"]["mean_expected_rank"] == 3
    assert metrics["pair_consistency"]["both_top_3"] == 0.5


@pytest.mark.parametrize("policy", comparison.POLICIES)
def test_correct_model_specific_formatting(policy: comparison.EncodingPolicy) -> None:
    encoder = FakeEncoder(policy)
    docs = [comparison.CorpusDocument(f"{name}.txt", name, "hash") for name in "abcd"]
    comparison.run_model(policy, encoder, docs, pairs(), "hash")
    assert encoder.calls[0] == [policy.document_prefix + name for name in "abcd"]
    assert encoder.calls[1] == [policy.query_prefix + "English"]
    assert encoder.calls[2] == [policy.query_prefix + "Русский"]
    if "e5" in policy.model_id:
        assert policy.query_prefix == "query: "
        assert policy.document_prefix == "passage: "
        assert not any("Represent this sentence" in text for call in encoder.calls for text in call)
    else:
        assert policy.document_prefix == ""


def test_negatives_and_overlapping_scores_never_set_production_threshold() -> None:
    measured = report()
    negative = measured["queries"][2]
    assert negative["expected_rank"] is None
    assert negative["reciprocal_rank"] is None
    assert len(negative["results"]) == 3
    analysis = measured["metrics"]["threshold_analysis"]
    assert analysis["highest_negative_top_1_similarity"] == 1
    assert analysis["experimental_candidate_threshold"] is None
    assert analysis["report_only"] is True


def test_threshold_uses_all_relevant_scores_including_outside_top_three() -> None:
    rows = report()["queries"]
    for row in rows:
        if row["expected_document"]:
            row["score_of_expected_document"] = 0.8 if row["language"] == "en" else 0.6
        else:
            row["rank_1_similarity"] = 0.4
    analysis = comparison.aggregate_full(rows)["threshold_analysis"]
    assert analysis["complete_observations"] is True
    assert analysis["separation_margin"] == pytest.approx(0.2)
    assert analysis["experimental_candidate_threshold"] == 0.5


def test_model_deltas_and_comparability_guards() -> None:
    baseline = report()
    candidate = report(comparison.POLICIES[1])
    candidate["metrics"]["languages"]["ru"].update(
        top_1_accuracy=1, top_3_recall=1, mrr=1, mean_expected_rank=1
    )
    result = comparison.compare_models(baseline, candidate)
    assert result["deltas"]["ru"]["top_1_accuracy"] == 1
    assert result["deltas"]["ru"]["top_3_recall"] == 1
    assert result["deltas"]["en"]["top_1_accuracy"] == 0
    assert result["recommendation"] == "strong candidate for production validation"
    for key in ("documents", "queries", "configuration"):
        invalid = deepcopy(candidate)
        if key == "documents":
            invalid[key][0]["sha256"] = "changed"
        elif key == "queries":
            invalid[key][0]["query"] = "changed"
        else:
            invalid[key]["manifest_sha256"] = "changed"
        with pytest.raises(ValueError):
            comparison.compare_models(baseline, invalid)


@pytest.mark.parametrize("vectors", [[[0, 0]], [[float("nan"), 1]], [[1, 2], [2, 3]], [[]]])
def test_invalid_vectors_rejected(vectors: list[list[float]]) -> None:
    with pytest.raises(ValueError):
        comparison.normalized_vectors(vectors, 1)


def test_ties_are_deterministic_by_filename_and_cosine_is_normalized() -> None:
    assert comparison.normalized_vectors([[3, 4]], 1).tolist() == [[0.6, 0.8]]

    class SameEncoder:
        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[3, 4] for _ in texts]

    docs = [comparison.CorpusDocument(f"{name}.txt", name, "hash") for name in "dcba"]
    measured = comparison.run_model(comparison.POLICIES[0], SameEncoder(), docs, pairs(), "hash")
    assert [item["filename"] for item in measured["queries"][0]["full_ranking"]] == [
        "a.txt",
        "b.txt",
        "c.txt",
        "d.txt",
    ]


def test_local_runtime_load_is_cpu_only_prefixes_explicit_and_dimension_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class FakeModel:
        def __init__(self, source: str, **kwargs: object) -> None:
            calls.append((source, kwargs))

        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            assert kwargs == {"normalize_embeddings": True, "batch_size": 32, "prompt": ""}
            return np.array([[1, 0] for _ in texts])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel)
    )
    encoder = comparison.BenchmarkEncoder(comparison.POLICIES[1], tmp_path, True)
    assert calls == [(str(tmp_path), {"device": "cpu", "local_files_only": True})]
    assert encoder.reported_dimension == 2
    assert encoder.encode(["query: example"]) == [[1, 0]]
    comparison.BenchmarkEncoder(comparison.POLICIES[1], None, False)
    assert calls[-1][1]["local_files_only"] is True
    comparison.BenchmarkEncoder(comparison.POLICIES[1], None, True)
    assert calls[-1][1]["local_files_only"] is False
    with pytest.raises(FileNotFoundError):
        comparison.BenchmarkEncoder(comparison.POLICIES[0], tmp_path / "missing", False)


def test_reports_preserve_12f_outputs_and_record_full_rank_csv(tmp_path: Path) -> None:
    baseline_path = tmp_path / "bge-small-en-v1.5_results.json"
    baseline_path.write_text("12F preserved", encoding="utf-8")
    comparison.save_reports([report(), report(comparison.POLICIES[1])], tmp_path)
    assert baseline_path.read_text() == "12F preserved"
    saved = json.loads((tmp_path / "multilingual-e5-small_comparison.json").read_text())
    assert saved["queries"][1]["expected_rank"] == 4
    with (tmp_path / "bge-small-en-v1.5_comparison.csv").open() as stream:
        row = next(csv.DictReader(stream))
        assert row["rank_4_document"] == "a.txt"
    assert (
        "BGE EN | BGE RU | E5 EN | E5 RU"
        in (tmp_path / "embedding_model_comparison.md").read_text()
    )
    with pytest.raises(FileExistsError):
        comparison.save_reports([report(), report(comparison.POLICIES[1])], tmp_path)


@pytest.mark.parametrize("mismatch", ["reported", "query"])
def test_dimension_mismatch_fails_explicitly(mismatch: str) -> None:
    policy = comparison.POLICIES[0]
    encoder = FakeEncoder(policy)
    if mismatch == "reported":
        encoder.reported_dimension = 384
    else:
        encoder.mapping[policy.query_prefix + "English"] = [1, 0, 0]
    docs = [comparison.CorpusDocument(f"{name}.txt", name, "hash") for name in "abcd"]
    with pytest.raises(ValueError, match="dimension"):
        comparison.run_model(policy, encoder, docs, pairs(), "hash")


def test_dry_run_validates_original_corpus_without_model_loading(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    backend = Path(__file__).parents[1]
    monkeypatch.setattr(
        comparison,
        "BenchmarkEncoder",
        lambda *args: pytest.fail("dry run must not initialize a model"),
    )
    comparison.main(
        [
            "--manifest",
            str(backend / "data/retrieval_benchmark/manifest.jsonl"),
            "--corpus-dir",
            str(backend.parent / "docs/orion_retrieval_kb_12_files"),
            "--dry-run",
        ]
    )
    assert "12 semantic documents, 28 EN/RU queries" in capsys.readouterr().out
