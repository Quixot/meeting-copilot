"""Frozen-input bake-off verification: synthetic logits, no ML imports or network."""

import copy
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from meeting_copilot_backend import relevance_bakeoff as bakeoff

BACKEND = Path(__file__).parents[1]
MANIFEST = BACKEND / "data/relevance_calibration/manifest.jsonl"
SOURCE = BACKEND / "data/retrieval_benchmark/manifest.jsonl"
CORPUS = BACKEND.parent / "docs/orion_retrieval_kb_12_files"


@pytest.fixture
def frozen_file(tmp_path):
    """Create a fake 13C report from tracked labels/text, never depend on private results."""
    cases = bakeoff.load_cases(MANIFEST)
    documents = bakeoff.load_corpus(CORPUS, bakeoff.load_manifest(SOURCE))
    rows = []
    for case in cases:
        names = [doc.filename for doc in documents]
        if case.expected_document:
            names.remove(case.expected_document)
            rank = 6 if (case.query_id, case.language) == ("P06", "ru") else 1
            names.insert(rank - 1, case.expected_document)
        ranking = [{"filename": name, "similarity": 0.9 - i * 0.02} for i, name in enumerate(names)]
        row = bakeoff.describe_query(case, ranking, [999.0] * 5)
        rows.append(row)
    report = {
        "configuration": {
            "candidate_k": 5,
            "e5_model": "intfloat/multilingual-e5-small",
            "manifest_sha256": bakeoff.digest(MANIFEST),
            "corpus": [{"filename": doc.filename, "sha256": doc.sha256} for doc in documents],
        },
        "queries": rows,
    }
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def dataset(frozen_file):
    return bakeoff.load_frozen(frozen_file, CORPUS, MANIFEST, SOURCE)


def test_frozen_candidate_loading_and_retrieval_ceiling(dataset, frozen_file):
    original = json.loads(frozen_file.read_text())
    assert dataset["identity"]["query_count"] == 24
    assert dataset["identity"]["pair_count"] == 120
    for row, old in zip(dataset["queries"], original["queries"], strict=True):
        assert row["query"] == old["query"]
        assert [c["filename"] for c in row["candidates"]] == [
            c["filename"] for c in old["candidates"]
        ]
        assert all("relevance_score" not in c for c in row["candidates"])
    assert dataset["queries"][0]["query"] == (
        "Нам нужно понять как запускать миграции отдельно от приложения."
    )
    assert dataset["identity"]["retrieval_ceiling"]["ru"] == {
        "positive_queries": 6,
        "retrieval_misses": ["P06"],
        "maximum_retrieval_aware_recall": 5 / 6,
        "recall_090_possible": False,
    }
    assert dataset == bakeoff.load_frozen(frozen_file, CORPUS, MANIFEST, SOURCE)


@pytest.mark.parametrize("change", ["hash", "filename", "query", "rank", "label", "full_rank"])
def test_frozen_mismatch_rejected(frozen_file, change):
    value = json.loads(frozen_file.read_text())
    row = value["queries"][0]
    if change == "hash":
        value["configuration"]["corpus"][0]["sha256"] = "wrong"
    elif change == "filename":
        row["candidates"][0]["filename"] = "missing.txt"
    elif change == "query":
        row["query"] += " rewritten"
    elif change == "rank":
        row["candidates"][0]["candidate_rank"] = 2
    elif change == "label":
        row["candidates"][0]["relevant"] = False
    else:
        row["expected_e5_rank"] = 6
    frozen_file.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError):
        bakeoff.load_frozen(frozen_file, CORPUS, MANIFEST, SOURCE)


@pytest.mark.parametrize("values", [[1, -2, 3], [[1], [-2], [3]]])
def test_score_shapes_preserve_raw_logits(values):
    assert bakeoff.normalize_scores(values, 3) == [1, -2, 3]


@pytest.mark.parametrize("values", [[[1, 2]], [float("nan")], [float("inf")], []])
def test_invalid_scores_rejected(values):
    with pytest.raises(ValueError):
        bakeoff.normalize_scores(values, 1)


def scored_queries(positive=2.0, negative=1.0):
    rows = []
    for language in ("en", "ru"):
        for query_id, expected in (("P01", "d0"), ("N01", None)):
            case = bakeoff.CalibrationCase(
                query_id=query_id,
                language=language,
                query="unchanged query",
                expected_document=expected,
            )
            ranking = [{"filename": f"d{i}", "similarity": 0.9 - i * 0.1} for i in range(6)]
            scores = [positive if i == 0 and expected else negative for i in range(5)]
            rows.append(bakeoff.describe_query(case, ranking, scores))
    return rows


def test_model_specific_thresholds_and_exact_interval():
    for positive, negative in ((2, 1), (120, 110), (-2, -3)):
        search = bakeoff.threshold_search(scored_queries(positive, negative))
        assert search["global_feasible"]
        assert search["selected_threshold"] == positive
        assert search["global_interval"]["lower"] == negative
        assert search["global_interval"]["upper"] == positive
        assert not search["global_interval"]["lower_inclusive"]
        assert search["global_interval"]["upper_inclusive"]
        for language in ("en", "ru"):
            point = search["selected_metrics"][language]
            assert point["candidate_pairs"]["precision"] == 1
            assert point["retrieval_aware_queries"]["recall"] == 1
            assert point["retrieval_aware_queries"]["fpr"] == 0


def test_tied_positive_negative_has_no_valid_threshold():
    search = bakeoff.threshold_search(scored_queries(2, 2))
    assert not search["global_feasible"]
    assert search["global_interval"] is None
    assert search["selected_threshold"] is None
    assert bakeoff.interval([0], [2])["lower"] is None


def test_retrieval_misses_are_separate_from_gate_misses(dataset):
    rows = [
        bakeoff.rescore(
            row, [2 if c["filename"] == row["expected_document"] else -2 for c in row["candidates"]]
        )
        for row in dataset["queries"]
    ]
    metrics = bakeoff.operating_metrics(rows, 0)
    assert metrics["ru"]["e5_retrieval_misses"] == 1
    assert metrics["ru"]["relevance_gate_false_negatives"] == 0
    assert metrics["ru"]["conditional_relevance_queries"]["fn"] == 0
    assert metrics["ru"]["conditional_relevance_queries"]["recall"] == 1
    assert metrics["ru"]["relevance_model_policy_pass"] is True
    assert metrics["ru"]["end_to_end_retrieval_policy_pass"] is False
    assert metrics["ru"]["retrieval_aware_queries"]["recall"] == 5 / 6
    assert metrics["en"]["retrieval_aware_queries"]["recall"] == 1
    search = bakeoff.threshold_search(rows)
    assert search["global_feasible"]
    assert not search["end_to_end_global_feasible"]
    strict = bakeoff.operating_metrics(rows, 3)
    assert strict["ru"]["e5_retrieval_misses"] == 1
    assert strict["ru"]["relevance_gate_false_negatives"] == 5
    assert strict["ru"]["conditional_relevance_queries"]["fn"] == 5
    assert strict["ru"]["retrieval_aware_queries"]["fn"] == 6


def test_retrievable_gate_miss_still_fails_component_policy(dataset):
    rows = [
        bakeoff.rescore(
            row, [2 if c["filename"] == row["expected_document"] else -2 for c in row["candidates"]]
        )
        for row in dataset["queries"]
    ]
    rejected = next(row for row in rows if (row["query_id"], row["language"]) == ("P01", "ru"))
    rejected["expected_score"] = -2
    next(c for c in rejected["candidates"] if c["relevant"])["relevance_score"] = -2
    metrics = bakeoff.operating_metrics(rows, 2)["ru"]
    assert metrics["conditional_relevance_queries"]["recall"] == 4 / 5
    assert metrics["relevance_gate_false_negatives"] == 1
    assert metrics["e5_retrieval_misses"] == 1
    assert metrics["retrieval_aware_queries"]["fn"] == 2
    assert metrics["maximum_possible_retrieval_recall"] == 5 / 6
    assert not metrics["relevance_model_policy_pass"]


def test_unretrievable_positive_candidates_still_affect_precision(dataset):
    rows = [
        bakeoff.rescore(
            row, [2 if c["filename"] == row["expected_document"] else -2 for c in row["candidates"]]
        )
        for row in dataset["queries"]
    ]
    missed = next(row for row in rows if (row["query_id"], row["language"]) == ("P06", "ru"))
    missed["candidates"][0]["relevance_score"] = 2
    metrics = bakeoff.operating_metrics(rows, 2)["ru"]
    assert metrics["conditional_relevance_queries"]["recall"] == 1
    assert metrics["candidate_pairs"]["fp"] == 1
    assert not metrics["relevance_model_policy_pass"]


def test_unselected_threshold_keeps_unmeasured_policy_metrics_null():
    rows = scored_queries(2, 2)
    search = bakeoff.threshold_search(rows)
    summary = bakeoff.policy_summary(rows, search)
    assert summary["relevance_model_policy_pass"] is False
    assert summary["end_to_end_retrieval_policy_pass"] is None
    for language in ("en", "ru"):
        assert summary[f"conditional_relevance_recall_{language}"] is None
        assert summary[f"no_answer_fpr_{language}"] is None
        assert summary[f"end_to_end_retrieval_recall_{language}"] is None
        assert summary[f"maximum_possible_retrieval_recall_{language}"] == 1


class FakeAdapter:
    def __init__(self, dataset):
        self.calls = []
        self.dataset = dataset
        self.metadata = {"parameter_count": 123, "device": "cpu"}

    def score_pairs(self, pairs):
        self.calls.append(copy.deepcopy(pairs))
        row = next(row for row in self.dataset["queries"] if row["query"] == pairs[0][0])
        expected = self.dataset["texts"].get(row["expected_document"])
        return [2.0 if passage == expected else -2.0 for _, passage in pairs]


def test_evaluation_latency_critical_cases_and_unchanged_pairs(dataset, monkeypatch):
    clock = iter(range(1000))
    monkeypatch.setattr(bakeoff, "perf_counter", lambda: next(clock) / 1000)
    adapter = FakeAdapter(dataset)
    result = bakeoff.evaluate_model(bakeoff.MODELS[0], dataset, adapter)
    assert len(adapter.calls) == 26  # First batch, warmup, then 24 warm batches.
    for row, pairs in zip(dataset["queries"], adapter.calls[2:], strict=True):
        assert pairs == [(row["query"], dataset["texts"][c["filename"]]) for c in row["candidates"]]
    assert result["latency"]["first_top5_ms"] == pytest.approx(1)
    latency = result["latency"]["warm_top5_ms"]
    assert latency["count"] == 24
    for key in ("median", "p95", "max"):
        assert latency[key] == pytest.approx(1)
    assert len(result["critical_cases"]) == 6
    assert {c["query_id"] for c in result["critical_cases"]} == {"P01", "P03", "P04", "P05", "N01"}
    assert result["critical_cases"][-1]["language"] == "en"
    dangerous = next(c for c in result["critical_cases"] if c["query_id"] == "N01")
    assert dangerous["document"] == "orion_05_embeddings.txt"
    assert not dangerous["relevant"]
    assert not dangerous["passes"]
    assert result["recommendation"] == "strong production candidate"
    summary = result["policy_summary"]
    assert summary["relevance_model_policy_pass"] is True
    assert summary["end_to_end_retrieval_policy_pass"] is False
    assert summary["conditional_relevance_recall_en"] == 1
    assert summary["conditional_relevance_recall_ru"] == 1
    assert summary["no_answer_fpr_en"] == summary["no_answer_fpr_ru"] == 0
    assert summary["end_to_end_retrieval_recall_en"] == 1
    assert summary["end_to_end_retrieval_recall_ru"] == 5 / 6
    assert summary["positive_query_count_ru"] == 6
    assert summary["retrieval_miss_count_en"] == 0
    assert summary["retrieval_miss_count_ru"] == 1
    assert summary["maximum_possible_retrieval_recall_en"] == 1
    assert summary["maximum_possible_retrieval_recall_ru"] == 5 / 6
    assert result["quality"]["en"]["roc_auc"] == 1


def test_all_four_models_continue_after_failure_and_reports_serialize(dataset, tmp_path):
    called = []

    def runner(spec):
        called.append(spec.model_id)
        if spec == bakeoff.MODELS[1]:
            raise RuntimeError("unsupported runtime")
        return bakeoff.evaluate_model(spec, dataset, FakeAdapter(dataset))

    report = bakeoff.run_models(dataset, runner)
    assert called == [spec.model_id for spec in bakeoff.MODELS]
    assert report["models"][1]["status"] == "failed"
    assert report["models"][1]["error"]["type"] == "RuntimeError"
    assert report["outcome"].startswith("recommend ")
    assert report["outcome"].endswith(" for production validation")
    bakeoff.save_report(report, tmp_path)
    parsed = json.loads((tmp_path / "relevance_model_bakeoff.json").read_text())
    assert len(parsed["models"]) == 4
    summary = parsed["models"][0]["policy_summary"]
    assert summary["relevance_model_policy_pass"] is True
    assert summary["end_to_end_retrieval_policy_pass"] is False
    markdown = (tmp_path / "relevance_model_bakeoff_report.md").read_text()
    assert "Critical hard-case comparison" in markdown
    assert "NOT numerically comparable" in markdown
    assert '"relevance_model_policy_pass": true' in markdown
    assert '"end_to_end_retrieval_policy_pass": false' in markdown
    assert "RU: 6 positive queries, 1 retrieval misses" in markdown
    assert "maximum Top-5 end-to-end recall = 5/6 = 0.8333" in markdown
    assert "complete RU E5 Top-5 pipeline cannot meet the 0.90" in markdown
    with (tmp_path / "relevance_model_bakeoff.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * 120 + 1
    assert rows[0]["relevance_model_policy_pass"] == "True"
    assert rows[0]["end_to_end_retrieval_policy_pass"] == "False"
    assert float(rows[0]["end_to_end_retrieval_recall_ru"]) == 5 / 6
    with pytest.raises(FileExistsError):
        bakeoff.save_report(report, tmp_path)


def test_model_selection_uses_component_quality_and_latency_not_pipeline_ceiling(dataset):
    first = bakeoff.evaluate_model(bakeoff.MODELS[0], dataset, FakeAdapter(dataset))
    faster = copy.deepcopy(first)
    faster["model_id"] = bakeoff.MODELS[1].model_id
    first["latency"]["warm_top5_ms"]["p95"] = 100
    faster["latency"]["warm_top5_ms"]["p95"] = 80
    assert not first["policy_summary"]["end_to_end_retrieval_policy_pass"]
    assert bakeoff.overall_outcome([first, faster]) == (
        f"recommend {bakeoff.MODELS[1].model_id} for production validation"
    )


def test_adapter_cpu_local_only_raw_logits_and_gte_scoped_consent(tmp_path, monkeypatch):
    calls = []
    threads = []
    identity = object()
    torch = SimpleNamespace(
        set_num_threads=threads.append,
        set_num_interop_threads=lambda value: None,
        get_num_threads=lambda: threads[-1],
        nn=SimpleNamespace(Identity=lambda: identity),
        float32="fp32",
    )

    class CrossEncoder:
        def __init__(self, path, **kwargs):
            calls.append((path, kwargs))
            self.config = SimpleNamespace(num_labels=1)
            self.max_length = kwargs["max_length"]
            self.model = SimpleNamespace(parameters=lambda: [])

        def predict(self, pairs, **kwargs):
            assert kwargs == {
                "batch_size": len(pairs),
                "apply_softmax": False,
                "prompt": "",
                "show_progress_bar": False,
            }
            return [[-3.5] for _ in pairs]

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=CrossEncoder)
    )
    for spec in bakeoff.MODELS:
        if spec.trust_remote_code:
            with pytest.raises(ValueError, match="explicit"):
                bakeoff.ModelAdapter(spec, tmp_path, 4, False)
        adapter = bakeoff.ModelAdapter(spec, tmp_path, 4, True)
        assert adapter.score_pairs([("unchanged", "passage")]) == [-3.5]
        kwargs = calls[-1][1]
        assert kwargs["device"] == "cpu"
        assert kwargs["local_files_only"] is True
        assert kwargs["trust_remote_code"] == (spec == bakeoff.MODELS[2])
        assert kwargs["activation_fn"] is identity
        assert kwargs["model_kwargs"] == {"dtype": "fp32"}
    with pytest.raises(FileNotFoundError):
        bakeoff.ModelAdapter(bakeoff.MODELS[0], tmp_path / "absent", 4, False)


@pytest.mark.parametrize(
    "p95,label",
    [
        (100, "excellent"),
        (200, "acceptable"),
        (350, "possible but requires product tradeoff"),
        (351, "probably too expensive for current live use"),
    ],
)
def test_latency_bands(p95, label):
    assert bakeoff.latency_band(p95) == label


def test_cli_dry_run_does_not_initialize_models(frozen_file, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Dry-run must not start model workers")

    monkeypatch.setattr(bakeoff.subprocess, "run", forbidden)
    monkeypatch.setattr(bakeoff, "ModelAdapter", forbidden)
    bakeoff.main(
        [
            "--dry-run",
            "--frozen-results",
            str(frozen_file),
            "--manifest",
            str(MANIFEST),
            "--source-manifest",
            str(SOURCE),
            "--corpus-dir",
            str(CORPUS),
        ]
    )
    assert "24 frozen queries / 120 pairs" in capsys.readouterr().out


def test_cli_launches_fresh_offline_workers_and_continues(frozen_file, tmp_path, monkeypatch):
    calls = []

    def fake_process(command, **kwargs):
        calls.append(command)
        assert command[:3] == [sys.executable, "-m", "meeting_copilot_backend.relevance_bakeoff"]
        environment = kwargs["env"]
        assert environment["HF_HUB_OFFLINE"] == "1"
        assert environment["TRANSFORMERS_OFFLINE"] == "1"
        assert environment["OMP_NUM_THREADS"] == "3"
        assert environment["MKL_NUM_THREADS"] == "3"
        assert kwargs["timeout"] == 60
        model_id = command[command.index("--worker") + 1]
        spec = next(spec for spec in bakeoff.MODELS if spec.model_id == model_id)
        output = Path(command[command.index("--worker-output") + 1])
        failure = bakeoff.failed_model(spec, RuntimeError("fake incompatibility"), "load")
        output.write_text(json.dumps(failure), encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(bakeoff.subprocess, "run", fake_process)
    output = tmp_path / "reports"
    bakeoff.main(
        [
            "--frozen-results",
            str(frozen_file),
            "--manifest",
            str(MANIFEST),
            "--source-manifest",
            str(SOURCE),
            "--corpus-dir",
            str(CORPUS),
            "--output-dir",
            str(output),
            "--threads",
            "3",
            "--timeout-seconds",
            "60",
        ]
    )
    assert len(calls) == 4
    assert len({command[command.index("--worker-output") + 1] for command in calls}) == 4
    report = json.loads((output / "relevance_model_bakeoff.json").read_text())
    assert all(row["status"] == "failed" for row in report["models"])


def test_worker_identity_mismatch_is_not_accepted(dataset):
    def wrong_input(spec):
        return {"model_id": spec.model_id, "status": "ok", "frozen_input_sha256": "wrong"}

    report = bakeoff.run_models(dataset, wrong_input)
    assert all(row["status"] == "failed" for row in report["models"])
    assert all("identity differs" in row["error"]["message"] for row in report["models"])
