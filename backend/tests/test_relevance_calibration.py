"""Calibration math and CLI tests with fake vectors/scores only."""

import json
from pathlib import Path

import pytest

from meeting_copilot_backend import relevance_calibration as calibration
from meeting_copilot_backend.retrieval_comparison import CorpusDocument


def cases():
    return [
        calibration.CalibrationCase(
            query_id="P01",
            language="ru",
            query=calibration.OBSERVED_QUERY,
            expected_document="d0.txt",
        ),
        calibration.CalibrationCase(
            query_id="P01", language="en", query="We need migrations.", expected_document="d0.txt"
        ),
        calibration.CalibrationCase(
            query_id="N01", language="ru", query="Какая модель?", expected_document=None
        ),
        calibration.CalibrationCase(
            query_id="N01", language="en", query="Which model?", expected_document=None
        ),
    ]


def ranking(expected_rank=1):
    names = [f"d{index}.txt" for index in range(6)]
    names.remove("d0.txt")
    names.insert(expected_rank - 1, "d0.txt")
    return [
        {"filename": name, "similarity": 0.9 - index * 0.05} for index, name in enumerate(names)
    ]


def measured(expected_rank=1):
    result = []
    for case in cases():
        ranks = ranking(expected_rank)
        scores = [0.2 if item["filename"] == case.expected_document else -0.4 for item in ranks[:5]]
        result.append(calibration.describe_query(case, ranks, scores))
    return result


def clean_result():
    pairs = []
    for language in ("en", "ru"):
        pairs.extend(
            [
                {
                    "language": language,
                    "relevant": True,
                    "kind": "positive",
                    "document": "d0.txt",
                    "query": "When should migrations run?",
                    "score": 3.0,
                },
                {
                    "language": language,
                    "relevant": False,
                    "kind": "hard_negative",
                    "document": "d1.txt",
                    "query": "When should migrations run?",
                    "score": -2.0,
                },
                {
                    "language": language,
                    "relevant": False,
                    "kind": "no_answer",
                    "document": "d2.txt",
                    "query": "Which model?",
                    "score": -1.0,
                },
            ]
        )
    return {"pairs": pairs}


def test_tracked_manifest_exact_live_text_and_language_counts():
    path = Path(__file__).parents[1] / "data/relevance_calibration/manifest.jsonl"
    parsed = calibration.load_cases(path)
    assert len(parsed) == 24
    for language in ("en", "ru"):
        assert (
            sum(item.language == language and item.expected_document is not None for item in parsed)
            == 6
        )
        assert (
            sum(item.language == language and item.expected_document is None for item in parsed)
            == 6
        )
    assert parsed[0].query == calibration.OBSERVED_QUERY
    assert parsed[0].expected_document == "orion_02_migrations.txt"


@pytest.mark.parametrize(
    "content",
    ["", "not json", "{}", '{"query_id":"x","language":"ru","query":"x","expected_document":42}'],
)
def test_bad_manifest_rejected(tmp_path, content):
    path = tmp_path / "manifest.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        calibration.load_cases(path)


def test_duplicate_or_missing_language_rejected(tmp_path):
    path = tmp_path / "manifest.jsonl"
    value = cases()[0].model_dump_json()
    for text in (value, value + "\n" + value):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            calibration.load_cases(path)


def test_expected_scoring_top5_and_no_answer_max():
    positive = calibration.describe_query(cases()[0], ranking(5), [-8, -7, -6, -5, -0.1922])
    assert positive["expected_e5_rank"] == 5
    assert positive["expected_score"] == -0.1922
    assert positive["expected_passes_zero"] is False
    assert positive["highest_is_expected"] is True
    assert positive["candidates"][0]["similarity"] == 0.9
    negative = calibration.describe_query(cases()[2], ranking(), [-1, -0.42, -2, -3, -4])
    assert negative["highest_score"] == -0.42
    assert negative["highest_document"] == "d1.txt"
    assert negative["no_answer_false_accept_at_zero"] is False


def test_missing_expected_is_unscored_not_fake_negative_score_or_dropped_fn():
    rows = measured(expected_rank=6)
    assert rows[0]["expected_e5_rank"] == 6
    assert rows[0]["expected_score"] is None
    assert rows[0]["expected_passes_zero"] is None
    metrics = calibration.split_metrics(rows, [0, -1])
    assert metrics["overall"]["missing_expected_count"] == 2
    point = metrics["overall"]["retrieval_aware_queries"][0]
    assert point["fn"] == 2 and point["recall"] == 0


def test_threshold_confusion_matrices_and_language_split():
    rows = measured()
    # One Russian positive is rejected at zero while English remains correct.
    rows[0]["candidates"][0]["relevance_score"] = -0.2
    rows[0]["expected_score"] = -0.2
    metrics = calibration.split_metrics(rows, [0, -0.5])
    assert metrics["en"]["candidate_pairs"]["thresholds_report_only"][0]["recall"] == 1
    assert metrics["ru"]["candidate_pairs"]["thresholds_report_only"][0]["recall"] == 0
    assert metrics["overall"]["retrieval_aware_queries"][0]["fn"] == 1
    low = metrics["overall"]["candidate_pairs"]["thresholds_report_only"][1]
    assert low["fp"] == 18 and low["tp"] == 2
    assert low["fpr"] == 1


def test_clean_vs_live_reports_signed_shift_and_does_not_merge():
    result = calibration.compare_clean(measured(), clean_result(), [0])
    for language in ("en", "ru"):
        shifts = result[language]["distribution_shifts"]
        assert shifts["positive_mean_delta"] == pytest.approx(-2.8)
        assert shifts["negative_mean_delta"] > 0
        assert result[language]["clean"]["positive"]["count"] == 1
        assert len(result[language]["matched_topic_positives"]) == 1


def test_external_observation_never_assumes_which_live_candidate_scored_max():
    rows = measured()
    rows[0] = calibration.describe_query(cases()[0], ranking(), [-0.1922, -8.3793, -4, -3, -2])
    same = calibration.compare_observation(rows, 0.1)
    assert same["external_observation"]["max_score_document"] is None
    assert same["isolated_max_document"] == "d0.txt"
    assert same["follow_up_input_investigation"] is False
    rows[0]["highest_score"] = 2.0
    changed = calibration.compare_observation(rows, 0.1)
    assert changed["follow_up_input_investigation"] is True


def test_recommendation_is_report_only_and_false_positives_block_lower_threshold():
    rows = measured()
    metrics = calibration.split_metrics(rows, [-0.5, 0, 0.5])
    result = calibration.recommendation(
        metrics, {"follow_up_input_investigation": False}, [-0.5, 0, 0.5]
    )
    assert result["zero_meets_declared_policy"] is True
    assert result["lower_thresholds_meeting_policy"] == []
    assert result["score_separation"]["maximum_no_answer_candidate_score"] == -0.4
    assert result["outcome"] == "threshold 0.0 remains supported"


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(texts)
        return [[1.0, 0.0] for _ in texts]


class FakeScorer:
    def __init__(self):
        self.calls = []

    def score(self, pairs):
        self.calls.append(pairs)
        return [
            0.2 if passage == "0" and query not in ("Какая модель?", "Which model?") else -0.4
            for query, passage in pairs
        ]


def test_fake_end_to_end_single_top5_batches_timings_and_reports(tmp_path):
    documents = [CorpusDocument(f"d{index}.txt", str(index), "hash") for index in range(6)]
    encoder, scorer = FakeEncoder(), FakeScorer()
    report = calibration.run_experiment(
        cases(), documents, encoder, scorer, clean_result(), [0, -0.5], 0.1, 1000
    )
    report["configuration"] = {"model": calibration.MODEL_ID}
    assert len(scorer.calls) == 6  # Cold, warmup, then 4 measured query batches.
    assert all(len(call) == 5 for call in scorer.calls)
    assert encoder.calls[0][0] == "passage: 0"
    assert encoder.calls[1] == ["query: " + calibration.OBSERVED_QUERY]
    assert report["latency"]["warm_top5_ms"]["count"] == 4
    assert report["latency"]["load_plus_first_ms_estimate"] >= 1000
    calibration.save_report(report, tmp_path)
    saved = json.loads((tmp_path / "live_relevance_results.json").read_text())
    assert saved["queries"][0]["query"] == calibration.OBSERVED_QUERY
    markdown = (tmp_path / "live_relevance_report.md").read_text()
    assert "Clean vs live-style" in markdown and "not probabilities" in markdown
    assert (tmp_path / "live_relevance_results.csv").exists()
    with pytest.raises(FileExistsError):
        calibration.save_report(report, tmp_path)


def test_dry_run_never_initializes_models(monkeypatch, capsys):
    monkeypatch.setattr(calibration, "load_inputs", lambda *args: (cases(), [], clean_result()))
    monkeypatch.setattr(calibration, "CPUScorer", lambda *args: pytest.fail("No real scorer"))
    monkeypatch.setattr(
        calibration, "BenchmarkEncoder", lambda *args: pytest.fail("No real embeddings")
    )
    calibration.main(["--dry-run"])
    assert "no model loaded" in capsys.readouterr().out
