"""M21A tooling is deterministic and never loads Whisper or connects to a KB."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from meeting_copilot_backend import stt_contextual_benchmark as benchmark
from meeting_copilot_backend.stt_terminology import CORE_GLOSSARY, core_hotwords

MANIFEST = Path(__file__).parents[1] / "data/stt_contextual_benchmark/manifest.jsonl"


def test_manifest_composition_and_no_kb_source() -> None:
    cases = benchmark.load_manifest(MANIFEST)
    assert len(cases) == 48
    assert Counter(case.category for case in cases) == {
        "isolated": 6,
        "python_sentence": 12,
        "hard_negative": 6,
        "ordinary_control": 6,
        "technical_control": 6,
        "ru_python": 6,
        "ru_control": 6,
    }
    assert {case.id for case in cases if case.reference in ("AsyncIO.", "GIL.", "CPython.")}
    assert all(
        not case.expected_terms for case in cases if case.category in benchmark.CONTROL_CATEGORIES
    )
    assert benchmark.PYTHON_GLOSSARY == (
        "Python",
        "CPython",
        "AsyncIO",
        "GIL",
        "coroutine",
        "awaitable",
        "TaskGroup",
        "ExceptionGroup",
        "contextvars",
        "subinterpreter",
        "free-threaded",
        "PyPy",
    )


def test_glossary_normalization_deduplication_and_explicit_empty(monkeypatch) -> None:
    assert benchmark.compose_glossary(("  AsyncIO  ", "asyncio", "TaskGroup", " taskgroup ")) == (
        "AsyncIO",
        "TaskGroup",
    )
    assert benchmark.resolve_hotwords("baseline") is None
    assert benchmark.resolve_hotwords("core") == core_hotwords()
    assert benchmark.resolve_hotwords("core_python") == " ".join(
        (*CORE_GLOSSARY, *benchmark.PYTHON_GLOSSARY)
    )
    assert benchmark.resolve_hotwords("core_python", explicit="") is None
    assert benchmark.resolve_hotwords("core_python", explicit="  ") is None
    monkeypatch.setenv("STT_HOTWORDS", "unrelated production hint")
    monkeypatch.setenv("DATABASE_URL", "do-not-open")
    monkeypatch.setenv("KB_TOPIC_GLOSSARY", "terms from a document")
    configs = [benchmark.benchmark_config("en", mode) for mode in benchmark.MODES]
    assert [config.hotwords for config in configs] == [
        None,
        core_hotwords(),
        benchmark.resolve_hotwords("core_python"),
    ]
    assert all(
        {key: value for key, value in vars(config).items() if key != "hotwords"}
        == {key: value for key, value in vars(configs[0]).items() if key != "hotwords"}
        for config in configs
    )
    assert all(not config.condition_on_previous_text for config in configs)


def test_term_matching_and_false_positive_accounting() -> None:
    cases = {case.id: case for case in benchmark.load_manifest(MANIFEST)}
    result = benchmark.score_case(cases["en_python_01"], "asyncio uses an event loop")
    assert result["terms"] == [{"term": "AsyncIO", "exact": False, "normalized": True}]
    assert benchmark.contains_term("CPYTHON", "CPython")
    assert not benchmark.contains_term("CPythonic", "CPython")
    assert not benchmark.contains_term("A task grouping", "TaskGroup")
    hard_negative = benchmark.score_case(cases["en_negative_01"], "GIL will call after lunch.")
    assert hard_negative["unexpected_terms"] == [{"term": "GIL", "kind": "substitution"}]
    insertion = benchmark.score_case(
        cases["en_ordinary_01"], "We should discuss the budget after lunch. GIL."
    )
    assert insertion["unexpected_terms"] == [{"term": "GIL", "kind": "insertion"}]
    assert (
        benchmark.score_case(cases["en_negative_01"], cases["en_negative_01"].reference)[
            "unexpected_terms"
        ]
        == []
    )


def _fake_run(cases, mode, hypotheses):
    config = benchmark.benchmark_config(cases[0].language, mode)
    return {
        "config": vars(config),
        "runtime": {},
        "aggregate": {"model_load_ms": 4},
        "samples": [
            {
                "sample_id": case.id,
                "hypothesis": hypotheses.get(case.id, case.reference),
                "normalized_hypothesis": hypotheses.get(case.id, case.reference).casefold(),
                "rtf": 0.25,
                "transcription_ms": 250,
                "no_speech_prob": 0.1,
                "avg_logprob": -0.2,
                "compression_ratio": 1.1,
                "model": config.model,
                "device": config.device,
                "compute_type": config.compute_type,
            }
            for case in cases
        ],
    }


def test_report_has_three_modes_per_term_control_ru_and_latency() -> None:
    all_cases = benchmark.load_manifest(MANIFEST)
    cases = [
        case
        for case in all_cases
        if case.id
        in {
            "en_iso_01",
            "en_iso_02",
            "en_negative_01",
            "en_ordinary_01",
            "ru_python_01",
            "ru_control_01",
        }
    ]
    runs = {}
    for language in ("en", "ru"):
        selected = [case for case in cases if case.language == language]
        for mode in benchmark.MODES:
            misses = (
                {
                    "en_iso_01": "A sink IO.",
                    "en_iso_02": "Jill.",
                    "ru_python_01": "В задачах работает цикл событий.",
                }
                if mode != "core_python"
                else {}
            )
            runs[language, mode] = _fake_run(selected, mode, misses)
    report = benchmark.build_report(cases, runs, MANIFEST)
    assert report["decision"] == "STRONG_WIN"
    assert report["overall"]["core_python"]["target_normalized_recall"] == 1
    assert report["overall"]["core"]["per_term"]["GIL"]["normalized"] == 0
    assert report["by_category"]["ordinary_control"]["core_python"]["wer"] == 0
    assert report["by_language"]["ru"]["core_python"]["ru_translation_flags"] == 0
    assert report["overall"]["core_python"]["median_rtf"] == 0.25
    assert report["overall"]["core_python"]["unexpected_glossary_terms"] == 0
    runs["en", "core_python"]["samples"][2]["hypothesis"] = "GIL will call after lunch."
    biased = benchmark.build_report(cases, runs, MANIFEST)
    assert biased["decision"] == "NO_GO"
    assert biased["overall"]["core_python"]["normal_word_substitutions"] == 1


def test_repeatability_plan_and_config_logging(tmp_path: Path) -> None:
    cases = benchmark.load_manifest(MANIFEST)
    by_id = {case.id: case for case in cases}
    targets = ["en_iso_01", "en_iso_02", "en_iso_03", "en_iso_04"]
    context = ["en_ordinary_01", "en_technical_01", "en_python_01"]
    plan = benchmark.replay_plan(cases, targets, context, repeats=2)
    assert Counter(stage for stage, _ in plan) == {
        "fresh": 4,
        "repeat_before": 8,
        "context": 3,
        "repeat_after": 8,
    }
    for sample_id in (*targets, *context):
        source = tmp_path / f"{sample_id}.wav"
        source.write_bytes(sample_id.encode())
        by_id[sample_id] = benchmark.ContextualCase(
            sample_id,
            source,
            "en",
            by_id[sample_id].category,
            by_id[sample_id].reference,
            by_id[sample_id].expected_terms,
        )
    plan = tuple((stage, by_id[case.id]) for stage, case in plan)
    run = _fake_run([case for _, case in plan], "core_python", {})
    report = benchmark.build_replay_report(plan, run)
    assert report["hotwords"] == benchmark.resolve_hotwords("core_python")
    assert report["config"]["condition_on_previous_text"] is False
    assert report["any_hypothesis_variation"] is False
    assert report["stage_analysis"]["en_iso_01"] == {
        "before_context_varies": False,
        "after_context_varies": False,
        "post_context_shift": False,
        "identical_wav_hash": True,
    }
    assert report["rows"][0]["wav_sha256"] == hashlib.sha256(b"en_iso_01").hexdigest()
    assert report["rows"][0]["diagnostics"]["no_speech_prob"] == 0.1
    assert report["rows"][0]["transcription_ms"] == 250
    run["samples"][-1]["hypothesis"] = "changed by context"
    changed = benchmark.build_replay_report(plan, run)
    assert changed["any_hypothesis_variation"] is True
    assert changed["stage_analysis"]["en_iso_04"]["post_context_shift"] is True
    assert changed["stage_analysis"]["en_iso_04"]["after_context_varies"] is True
    with pytest.raises(ValueError, match="one language"):
        benchmark.replay_plan(cases, ["en_iso_01"], ["ru_control_01", "en_ordinary_01"])


def test_dry_run_never_loads_model_or_writes_output(monkeypatch, capsys, tmp_path: Path) -> None:
    class ForbiddenRunner:
        def __init__(self, *_args, **_kwargs):
            pytest.fail("Dry-run loaded the model")

    monkeypatch.setattr(benchmark, "STTBenchmarkRunner", ForbiddenRunner)
    output = tmp_path / "report.json"
    benchmark.main(["benchmark", "--manifest", str(MANIFEST), "--output", str(output), "--dry-run"])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["clips"] == 48 and len(parsed["missing_wavs"]) == 48
    benchmark.main(
        [
            "repeatability",
            "--manifest",
            str(MANIFEST),
            "--output",
            str(output),
            "--mode",
            "core",
            "--target-id",
            "en_iso_01",
            "--context-id",
            "en_ordinary_01",
            "--context-id",
            "en_python_01",
            "--dry-run",
        ]
    )
    replay = json.loads(capsys.readouterr().out)
    assert replay["config"]["hotwords"] == core_hotwords()
    assert [row[0] for row in replay["plan"]][:1] == ["fresh"]
    assert not output.exists()
