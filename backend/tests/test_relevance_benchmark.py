import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from meeting_copilot_backend import relevance_benchmark as benchmark
from meeting_copilot_backend.retrieval_comparison import CorpusDocument


def setup():
    docs = [CorpusDocument(f"{letter}.txt", letter, "hash") for letter in "abcde"]

    def ranking(names):
        return [{"filename": f"{name}.txt", "similarity": 0.8} for name in names]

    saved = {
        ("Q08", "en"): {"expected_document": "e.txt", "full_ranking": ranking("eabcd")},
        ("Q08", "ru"): {"expected_document": "e.txt", "full_ranking": ranking("abcde")},
    }
    negatives = {("N01", language): ranking("abcde") for language in ("en", "ru")}
    specs = []
    for language in ("en", "ru"):
        common = {"query_id": "Q08", "language": language, "query": "answer"}
        specs.append(benchmark.PairSpec(**common, relevant=True, kind="positive", document="e.txt"))
        specs.append(
            benchmark.PairSpec(**common, relevant=False, kind="hard_negative", document="b.txt")
        )
        for rank in (1, 2, 3):
            specs.append(
                benchmark.PairSpec(
                    query_id="N01",
                    language=language,
                    query="unanswerable",
                    relevant=False,
                    kind="no_answer",
                    candidate_rank=rank,
                )
            )
    return specs, docs, saved, negatives


class FakeScorer:
    def __init__(self):
        self.calls = []

    def score(self, pairs):
        self.calls.append(pairs)
        return [10.0 if query == "answer" and passage == "e" else -8.0 for query, passage in pairs]


def evaluate():
    scorer = FakeScorer()
    result = benchmark.evaluate(*setup(), scorer, [-10, 0, 11], 10000)
    result["configuration"] = {
        "model": benchmark.MODEL_ID,
        "score_semantics": benchmark.SCORE_SEMANTICS,
    }
    return result, scorer


def test_tracked_manifest_counts_and_difficult_negative_recipes():
    path = Path(__file__).parents[1] / "data/relevance_benchmark/manifest.jsonl"
    pairs = benchmark.load_pairs(path)
    assert len(pairs) == 84
    assert sum(pair.relevant for pair in pairs) == 24
    assert sum(pair.kind == "hard_negative" for pair in pairs) == 24
    assert sum(pair.kind == "no_answer" for pair in pairs) == 36
    for language in ("en", "ru"):
        assert sum(pair.relevant and pair.language == language for pair in pairs) == 12
    assert any("payment" in pair.query for pair in pairs)
    assert any("платёжный" in pair.query for pair in pairs)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {
            "query_id": "x",
            "language": "fr",
            "query": "test",
            "document": "a",
            "relevant": True,
            "kind": "positive",
        },
        {
            "query_id": "x",
            "language": "en",
            "query": "test",
            "document": "a",
            "relevant": False,
            "kind": "positive",
        },
        {
            "query_id": "x",
            "language": "en",
            "query": "test",
            "candidate_rank": 4,
            "relevant": False,
            "kind": "no_answer",
        },
    ],
)
def test_manifest_validation_rejects_bad_pairs(tmp_path: Path, data):
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        benchmark.load_pairs(path)


def test_empty_duplicate_and_conflicting_manifests(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        benchmark.load_pairs(path)
    pair = setup()[0][0]
    path.write_text(pair.model_dump_json() + "\n" + pair.model_dump_json())
    with pytest.raises(ValueError, match="Duplicate"):
        benchmark.load_pairs(path)


def test_threshold_precision_recall_and_language_independent_aggregation():
    rows = [
        {"score": score, "relevant": label, "kind": "positive" if label else "hard_negative"}
        for score, label in [(3, True), (-1, True), (2, False), (-2, False)]
    ]
    point = benchmark.threshold_metrics(rows, 0)
    assert (point["precision"], point["recall"], point["fpr"], point["fnr"]) == (0.5,) * 4
    metrics = benchmark.pair_metrics(rows, [0, 4])
    assert metrics["positive"]["count"] == 2
    assert metrics["negative"]["count"] == 2
    assert metrics["roc_auc"] == 0.75
    assert metrics["pr_auc_average_precision"] == pytest.approx(5 / 6)
    assert metrics["thresholds_report_only"][1]["precision"] is None


def test_roc_ties_get_half_credit_and_no_positive_auc_is_undefined():
    rows = [
        {"score": 1, "relevant": label, "kind": "positive" if label else "hard_negative"}
        for label in (True, False)
    ]
    assert benchmark.pair_metrics(rows, [])["roc_auc"] == 0.5
    assert benchmark.pair_metrics(rows[1:], [])["roc_auc"] is None


def test_reranking_and_missing_candidates():
    ranking = [{"filename": f"{name}.txt"} for name in "abc"]
    result = benchmark.rerank(ranking, [0, 3, 2], "b.txt")
    assert result["before_rank"] == 2
    assert result["after_rank"] == 1
    assert result["score_gap"] == 1
    assert result["max_score"] == 3
    assert result["mean_score"] == pytest.approx(5 / 3)
    missing = benchmark.rerank(ranking, [0, 3, 2], "e.txt")
    assert missing["missing_from_candidates"]
    assert missing["after_rank"] is None


def test_model_free_evaluation_top5_no_answer_language_metrics_and_latency():
    result, scorer = evaluate()
    assert result["ranking_metrics"]["en"]["after"]["mrr_at_3"] == 1
    assert result["ranking_metrics"]["ru"]["after"]["mrr_at_3"] == 0
    assert result["ranking_metrics"]["ru"]["before"]["top_3_recall"] == 0
    assert result["q08_ru_top5_diagnostic"]["before_rank"] == 5
    assert result["q08_ru_top5_diagnostic"]["after_rank"] == 1
    assert len(result["no_answer"]) == 2
    assert all(row["max_score"] == -8 and row["score_gap"] == 0 for row in result["no_answer"])
    assert result["abstention_summary"]["no_answer_max_scores"]["max"] == -8
    assert result["latency"]["single_pair_ms"]["count"] == 10
    assert result["latency"]["batch_of_3_ms"]["count"] == 4
    assert result["thresholds_report_only"]
    assert any(len(call) == 3 for call in scorer.calls)
    assert result["pair_metrics"]["en"]["positive"]["count"] == 1


def test_latency_aggregation():
    assert benchmark.distribution([1, 2, 3, 4])["median"] == 2.5
    assert benchmark.distribution([1, 2, 3, 4])["p95"] == pytest.approx(3.85)
    assert benchmark.distribution([])["median"] is None


def test_report_and_concrete_resolved_manifest_round_trip(tmp_path: Path):
    result, _ = evaluate()
    benchmark.write_outputs(result, tmp_path)
    assert (tmp_path / "cross_encoder_results.csv").exists()
    report = (tmp_path / "cross_encoder_report.md").read_text()
    assert "raw logits" in report and "not calibrated probabilities" in report
    assert "Q08 RU Top-5" in report and "report-only" in report
    resolved = benchmark.load_pairs(tmp_path / "resolved_manifest.jsonl")
    assert len(resolved) == 10
    assert all(pair.document is not None and pair.candidate_rank is None for pair in resolved)
    with pytest.raises(FileExistsError):
        benchmark.write_outputs(result, tmp_path)


def test_cpu_adapter_uses_identity_raw_logits_and_never_falls_back(tmp_path: Path, monkeypatch):
    calls = []
    identity = object()

    class FakeModel:
        def __init__(self, source, **kwargs):
            calls.append((source, kwargs))
            self.config = SimpleNamespace(num_labels=1)
            self.model = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 123)])
            self.max_length = 512

        def predict(self, pairs, **kwargs):
            assert kwargs["apply_softmax"] is False
            return [-2.0] * len(pairs)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(nn=SimpleNamespace(Identity=lambda: identity), get_num_threads=lambda: 1),
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeModel)
    )
    scorer = benchmark.CPUScorer(tmp_path, False)
    assert calls[0][1] == {"device": "cpu", "local_files_only": True, "activation_fn": identity}
    assert scorer.score([("q", "p")]) == [-2]
    assert scorer.metadata["parameter_count"] == 123
    with pytest.raises(FileNotFoundError):
        benchmark.CPUScorer(tmp_path / "missing", False)


def test_dry_run_never_loads_models(monkeypatch, tmp_path: Path, capsys):
    monkeypatch.setattr(benchmark, "load_inputs", lambda *args: ([None] * 84, [], {}))
    monkeypatch.setattr(benchmark, "CPUScorer", lambda *args: pytest.fail("No model in dry run"))
    monkeypatch.setattr(
        benchmark, "BenchmarkEncoder", lambda *args: pytest.fail("No E5 in dry run")
    )
    benchmark.main(["--dry-run"])
    assert "no models loaded" in capsys.readouterr().out
