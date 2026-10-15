"""Model-free terminology benchmark tests; no WAV inference, Whisper, or CUDA."""

import json
from collections import Counter
from pathlib import Path

import pytest

from meeting_copilot_backend import stt_terminology_benchmark as benchmark

MANIFEST = Path(__file__).parents[1] / "data/stt_terminology_benchmark/manifest.jsonl"


def case(
    sample_id: str,
    language: str,
    category: str,
    reference: str,
    terms: tuple[str, ...],
    tmp_path: Path,
) -> benchmark.TerminologyCase:
    return benchmark.TerminologyCase(
        sample_id, language, category, reference, terms, tmp_path / f"{sample_id}.wav"
    )


def small_corpus(tmp_path: Path):
    return [
        case(
            "en_term",
            "en",
            "terminology",
            "The access token expires soon.",
            ("access token",),
            tmp_path,
        ),
        case("en_control", "en", "control", "We should discuss this after lunch.", (), tmp_path),
        case(
            "ru_term", "ru", "terminology", "Как проверить что backend жив?", ("backend",), tmp_path
        ),
        case("ru_control", "ru", "control", "Нам нужно обсудить это после обеда.", (), tmp_path),
    ]


def observations():
    return {
        ("en", "baseline"): {
            "en_term": ("The Axis Token expires soon.", 0.5),
            "en_control": ("We should discuss this after lunch.", 0.4),
        },
        ("en", "core"): {
            "en_term": ("The access token expires soon.", 0.55),
            "en_control": ("We should discuss this after lunch.", 0.42),
        },
        ("ru", "baseline"): {
            "ru_term": ("Как проверить что бекенд жив?", 0.8),
            "ru_control": ("Нам нужно обсудить это после обеда.", 0.7),
        },
        ("ru", "core"): {
            "ru_term": ("Как проверить что backend жив?", 0.82),
            "ru_control": ("Нам нужно обсудить это после обеда.", 0.72),
        },
    }


def test_manifest_counts_hard_cases_and_controls():
    cases = benchmark.load_manifest(MANIFEST)
    counts = Counter((item.language, item.category) for item in cases)
    assert counts == {
        ("en", "terminology"): 16,
        ("ru", "terminology"): 16,
        ("en", "control"): 7,
        ("ru", "control"): 7,
    }
    by_id = {item.id: item for item in cases}
    assert by_id["ru_term_01"].reference == "Нужно понять сколько живёт access token."
    assert by_id["ru_term_02"].reference == "Как проверить что backend жив?"
    assert by_id["en_term_01"].reference == "We need to know how long the access token lives."
    assert by_id["en_term_09"].reference == "The services run locally with Docker Compose."
    assert all(not item.expected_terms for item in cases if item.category == "control")


def test_glossary_string_and_only_hotwords_differ_between_configs():
    assert benchmark.core_hotwords() == (
        "backend frontend access token refresh token Alembic pgvector FastAPI "
        "PostgreSQL Docker Compose Celery Redis MinIO"
    )
    for language in ("en", "ru"):
        baseline = benchmark.benchmark_config(language, "local_hq", "baseline")
        core = benchmark.benchmark_config(language, "local_hq", "core")
        assert baseline.hotwords is None
        assert core.hotwords == benchmark.core_hotwords()
        assert {key: value for key, value in vars(baseline).items() if key != "hotwords"} == {
            key: value for key, value in vars(core).items() if key != "hotwords"
        }
        assert (baseline.model, baseline.device, baseline.compute_type, baseline.language) == (
            ("distil-large-v3.5", "cuda", "int8_float16", "en")
            if language == "en"
            else ("large-v3-turbo", "cuda", "int8_float16", "ru")
        )
    with pytest.raises(ValueError):
        benchmark.benchmark_config("ru", "cuda", "core")


def test_exact_and_normalized_term_matching(tmp_path):
    fastapi = case(
        "fastapi", "en", "terminology", "The service uses FastAPI.", ("FastAPI",), tmp_path
    )
    scored = benchmark.score_case(fastapi, "The service uses Fast API.")
    assert scored["terms"] == [
        {"term": "FastAPI", "exact": False, "normalized": True, "miss_kind": None}
    ]
    assert benchmark.contains_term("Access Token", "access token")
    assert not benchmark.contains_term("Axis Token", "access token")
    assert not benchmark.contains_term("excess token", "access token")
    assert not benchmark.contains_term("a backendless process", "backend")


def test_target_substitution_and_deletion_counts(tmp_path):
    target = case("term", "en", "terminology", "access token", ("access token",), tmp_path)
    assert benchmark.score_case(target, "Axis Token")["terms"][0]["miss_kind"] == "substitution"
    assert benchmark.score_case(target, "")["terms"][0]["miss_kind"] == "deletion"


def test_control_hallucination_and_ru_translation_flags(tmp_path):
    control = case("control", "en", "control", "We should discuss this after lunch.", (), tmp_path)
    assert benchmark.score_case(control, "We should discuss this after lunch, backend.")[
        "unexpected_terms"
    ] == ["backend"]
    russian = case(
        "ru", "ru", "terminology", "Как проверить что backend жив?", ("backend",), tmp_path
    )
    assert benchmark.possible_ru_to_en_translation(
        russian, "How do we check that the backend is alive?"
    )
    assert not benchmark.possible_ru_to_en_translation(russian, russian.reference)


def test_per_language_aggregation_comparison_and_recommendations(tmp_path):
    report = benchmark.build_report(
        small_corpus(tmp_path), observations(), manifest=MANIFEST, profile="local_hq"
    )
    assert report["decision"] == "strong_win"
    assert report["aggregate"]["en"]["baseline"]["normalized_term_recall"] == 0
    assert report["aggregate"]["en"]["core"]["normalized_term_recall"] == 1
    assert report["aggregate"]["ru"]["core"]["per_term"]["backend"]["normalized"] == 1
    assert report["overall"]["core"]["term_precision"] == 1
    assert report["comparison"]["en"]["normalized_term_recall"] == 1
    assert report["comparison"]["en"]["median_rtf"] > 0
    assert report["term_recommendations"]["access token"] == "keep"
    assert report["term_recommendations"]["backend"] == "keep"
    assert report["term_recommendations"]["Redis"] == "uncertain"


def test_unsafe_decision_and_individual_regression_flags(tmp_path):
    changed = observations()
    changed["ru", "core"]["ru_term"] = ("How do we check that the backend is alive?", 0.82)
    changed["en", "core"]["en_control"] = ("We should discuss backend after lunch.", 0.42)
    report = benchmark.build_report(
        small_corpus(tmp_path), changed, manifest=MANIFEST, profile="local_hq"
    )
    assert report["decision"] == "unsafe"
    by_id = {row["utterance_id"]: row for row in report["samples"]}
    assert "control_glossary_hallucination" in by_id["en_control"]["regression_flags"]
    assert "possible_ru_to_en_translation" in by_id["ru_term"]["regression_flags"]
    assert "en_control" in report["interesting_failures"]
    assert report["term_recommendations"]["backend"] == "remove"


def test_mixed_and_no_benefit_decisions(tmp_path):
    changed = observations()
    changed["en", "core"]["en_control"] = ("We should discuss it after lunch.", 0.42)
    mixed = benchmark.build_report(
        small_corpus(tmp_path), changed, manifest=MANIFEST, profile="local_hq"
    )
    assert mixed["decision"] == "mixed"
    no_change = observations()
    no_change["en", "core"]["en_term"] = no_change["en", "baseline"]["en_term"]
    no_change["ru", "core"]["ru_term"] = no_change["ru", "baseline"]["ru_term"]
    no_benefit = benchmark.build_report(
        small_corpus(tmp_path), no_change, manifest=MANIFEST, profile="local_hq"
    )
    assert no_benefit["decision"] == "no_benefit"


def test_single_mode_is_not_a_recommendation(tmp_path):
    baseline = {key: value for key, value in observations().items() if key[1] == "baseline"}
    report = benchmark.build_report(
        small_corpus(tmp_path), baseline, manifest=MANIFEST, profile="local_hq"
    )
    assert report["decision"] == "not_evaluated"
    assert report["term_recommendations"]["backend"] == "uncertain"


def test_report_generation_json_csv_markdown(tmp_path):
    report = benchmark.build_report(
        small_corpus(tmp_path), observations(), manifest=MANIFEST, profile="local_hq"
    )
    paths = benchmark.write_outputs(report, tmp_path / "results")
    assert [path.name for path in paths] == [
        "stt_terminology_benchmark.json",
        "stt_terminology_benchmark.csv",
        "stt_terminology_benchmark_report.md",
    ]
    assert json.loads(paths[0].read_text())["decision"] == "strong_win"
    assert "en_term" in paths[1].read_text()
    markdown = paths[2].read_text()
    assert "## Per-utterance comparison" in markdown
    assert "## Interesting failures" in markdown
    with pytest.raises(FileExistsError):
        benchmark.write_outputs(report, tmp_path / "results")


def test_cli_help_and_dry_run_require_no_wavs_or_model(monkeypatch, capsys, tmp_path):
    class ForbiddenRunner:
        def __init__(self, *args, **kwargs):
            pytest.fail("dry-run must not construct a model runner")

    monkeypatch.setattr(benchmark, "STTBenchmarkRunner", ForbiddenRunner)
    with pytest.raises(SystemExit) as result:
        benchmark.main(["--help"])
    assert result.value.code == 0
    assert "--mode" in capsys.readouterr().out
    benchmark.main(
        [
            "--manifest",
            str(MANIFEST),
            "--language",
            "all",
            "--profile",
            "local_hq",
            "--output-dir",
            str(tmp_path / "results"),
            "--mode",
            "both",
            "--dry-run",
        ]
    )
    output = json.loads(capsys.readouterr().out)
    assert output["sample_count"] == 46
    assert output["baseline_hotwords"] is None
    assert output["missing_wavs"] == [
        str(item.audio_path)
        for item in benchmark.load_manifest(MANIFEST)
        if not item.audio_path.is_file()
    ]
    assert not (tmp_path / "results").exists()
    missing_manifest = tmp_path / "missing.jsonl"
    missing_manifest.write_text(
        json.dumps(
            {
                "id": "missing_term",
                "audio": "missing.wav",
                "language": "en",
                "category": "terminology",
                "reference": "We need the access token.",
                "expected_terms": ["access token"],
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="Record the missing WAVs"):
        benchmark.main(
            [
                "--manifest",
                str(missing_manifest),
                "--language",
                "en",
                "--profile",
                "cuda",
                "--output-dir",
                str(tmp_path / "results"),
                "--mode",
                "core",
            ]
        )
