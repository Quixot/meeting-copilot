import json
from pathlib import Path

import pytest

from meeting_copilot_backend.suggestion_eval import (
    SCENARIO_SET_VERSION,
    EvaluationResult,
    EvaluationScenario,
    aggregate,
    run,
    scenarios,
    score,
    serialize_results,
)
from meeting_copilot_backend.suggestions import (
    MeetingUtterance,
    Suggestion,
    SuggestionRequest,
    SuggestionResponse,
)


def scenario(**overrides: object) -> EvaluationScenario:
    values: dict[str, object] = {
        "id": "example",
        "title": "Example",
        "description": "A deterministic test scenario.",
        "conversation": [MeetingUtterance(source="microphone", text="Discuss the decision.")],
        "knowledge": [{"chunk_id": "chunk-1", "text": "Known decision."}],
        "should_speak": True,
        "expected_any_kinds": {"fact"},
        "min_suggestions": 1,
    }
    values.update(overrides)
    return EvaluationScenario(**values)


def suggestion(
    kind: str = "fact",
    text: str = "Known decision.",
    evidence: list[str] | None = None,
) -> Suggestion:
    return Suggestion(
        kind=kind,
        text=text,
        evidence_chunk_ids=["chunk-1"] if evidence is None else evidence,
    )


def test_scenario_validation_and_category_coverage() -> None:
    assert len(scenarios()) == 18
    scenario_ids = {item.id for item in scenarios()}
    assert any("greeting" in item for item in scenario_ids)
    assert any("acknowledgement" in item for item in scenario_ids)
    assert any("harmless-known-fact" in item for item in scenario_ids)
    assert any("no-useful-knowledge" in item for item in scenario_ids)
    assert any("previous-decision" in item for item in scenario_ids)
    assert any("contradiction" in item for item in scenario_ids)
    assert any("technical-risk" in item for item in scenario_ids)
    assert any("missing-information" in item for item in scenario_ids)
    assert any("action" in item for item in scenario_ids)
    assert any("suggested-response" in item for item in scenario_ids)
    assert any("useful-question" in item for item in scenario_ids)
    assert any("recent-suggestion" in item for item in scenario_ids)
    assert any("mixed-sources" in item for item in scenario_ids)
    with pytest.raises(ValueError, match="id"):
        scenario(id="")
    with pytest.raises(ValueError, match="bounds"):
        scenario(min_suggestions=2, max_suggestions=1)
    with pytest.raises(ValueError, match="max-three"):
        scenario(max_suggestions=4)


def test_should_speak_and_kind_checks_cover_true_positive_and_errors() -> None:
    expected = scenario()
    assert score(expected, [suggestion()])["spoke_when_expected"]
    assert score(expected, [suggestion()])["expected_kind_hit"]
    assert not score(expected, [suggestion(kind="question", evidence=[])])["expected_kind_hit"]

    silence = scenario(should_speak=False, min_suggestions=0, expected_any_kinds=set())
    assert not score(silence, [suggestion()])["spoke_when_expected"]
    assert score(silence, [])["spoke_when_expected"]
    assert not score(expected, [])["spoke_when_expected"]


def test_structural_checks_cover_counts_evidence_duplicates_and_forbidden_kinds() -> None:
    expected = scenario(forbidden_kinds={"question"})
    assert score(expected, [suggestion()])["grounding_valid"]
    assert score(expected, [suggestion()])["unknown_evidence_violation"]
    assert not score(expected, [suggestion(evidence=["unknown"])])["unknown_evidence_violation"]
    assert not score(expected, [suggestion(evidence=[])])["grounding_valid"]
    assert not score(expected, [suggestion(kind="question", evidence=[])])[
        "forbidden_kind_violation"
    ]
    assert not score(expected, [suggestion(), suggestion(text="known decision.")])[
        "duplicate_exact_or_normalized"
    ]
    assert not score(
        expected,
        [
            suggestion(),
            suggestion(text="Other"),
            suggestion(text="Third"),
            suggestion(text="Fourth"),
        ],
    )["max_three_contract"]
    assert not score(
        expected,
        [
            suggestion(),
            suggestion(text="Other"),
            suggestion(text="Third"),
            suggestion(text="Fourth"),
        ],
    )["suggestion_count_valid"]


def test_recent_suggestion_repetition_and_aggregate_metrics() -> None:
    expected = scenario(recent_suggestions=[Suggestion(kind="action", text="Known decision.")])
    repeated = EvaluationResult(
        "example",
        [suggestion()],
        1,
        score(expected, [suggestion()]),
        {"usefulness": None},
    )
    assert not repeated.checks["duplicate_exact_or_normalized"]
    failed_silence = EvaluationResult(
        "silence",
        [suggestion()],
        1,
        {"spoke_when_expected": False},
        {},
    )
    failed_speech = EvaluationResult(
        "speech",
        [],
        1,
        {"spoke_when_expected": False},
        {},
    )
    metrics = aggregate([repeated, failed_silence, failed_speech])
    assert metrics["passed"] == 0
    assert metrics["total"] == 3
    assert metrics["should_speak_false_positives"] == 1
    assert metrics["should_speak_false_negatives"] == 1


def test_serialized_baseline_has_stable_metadata_and_empty_human_review() -> None:
    result = EvaluationResult(
        scenarios()[0].id,
        [],
        0,
        score(scenarios()[0], []),
        {"usefulness": None, "grounding": None},
    )
    serialized = serialize_results([result])[0]
    assert serialized["expected"]["should_speak"] is False
    assert serialized["suggestions"] == []
    assert serialized["human_review"] == {"usefulness": None, "grounding": None}
    assert json.loads(json.dumps(serialized))["id"] == result.scenario_id


@pytest.mark.anyio
async def test_fake_provider_runs_all_scenarios_without_network() -> None:
    results = await run("fake")
    assert len(results) == 18
    assert all(result.latency_ms >= 0 for result in results)
    assert all(result.human_review["usefulness"] is None for result in results)


def test_main_writes_baseline_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output = tmp_path / "baseline.json"
    monkeypatch.setattr(
        "sys.argv",
        ["meeting-copilot-eval", "--provider", "fake", "--output", str(output)],
    )
    from meeting_copilot_backend import suggestion_eval

    suggestion_eval.main()
    payload = json.loads(output.read_text())
    assert payload["schema_version"] == 1
    assert payload["scenario_set_version"] == 3
    assert payload["provider"] == "fake"
    assert len(payload["results"]) == 18


def test_scenario_set_v3_corrects_only_reviewed_fixtures() -> None:
    definitions = {item.id: item for item in scenarios()}

    assert SCENARIO_SET_VERSION == 3
    assert len(definitions) == 18

    transaction = definitions["reasoning-technical-risk"]
    assert transaction.expected_any_kinds == {"technical_risk"}
    assert "partial updates and inconsistent state" in transaction.knowledge[0]["text"]
    assert "transaction boundaries" in transaction.conversation[0].text

    validation = definitions["reasoning-technical-risk-followup"]
    assert validation.expected_any_kinds == {"technical_risk"}
    assert "Server-side validation is authoritative" in validation.knowledge[0]["text"]
    assert "invalid requests to reach the backend" in validation.knowledge[0]["text"]

    action = definitions["reasoning-action"]
    assert action.expected_any_kinds == {"action"}
    assert "Alex will update project.md" in action.conversation[0].text

    useful_question = definitions["reasoning-useful-question"]
    assert useful_question.expected_any_kinds == {"question"}

    deduplication = definitions["reasoning-recent-suggestion-deduplication"]
    assert deduplication.should_speak is False
    assert deduplication.expected_any_kinds == set()
    assert deduplication.min_suggestions == 0
    assert deduplication.max_suggestions == 0
    assert deduplication.recent_suggestions[0].text == deduplication.conversation[0].text

    harmless_fact = definitions["silence-harmless-known-fact-4"]
    assert harmless_fact.should_speak is False
    assert harmless_fact.conversation[0].text == "The meeting starts at nine."

    missing_information = definitions["reasoning-missing-information"]
    assert missing_information.expected_any_kinds == {"missing_information"}

    mixed_sources = definitions["reasoning-mixed-sources"]
    assert mixed_sources.expected_any_kinds == {"previous_decision", "suggested_response"}
    assert missing_information.knowledge[0]["text"] == "Python owns business logic."


class RecentActionEchoGenerator:
    def __init__(self) -> None:
        self.raw_echoes: list[Suggestion] = []

    async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
        if not request.recent_suggestions:
            return SuggestionResponse()
        echo = Suggestion(kind="action", text="Repeat the recent action.")
        self.raw_echoes.append(echo)
        return SuggestionResponse(suggestions=[echo])


@pytest.mark.anyio
async def test_evaluation_scores_postprocessed_suggestions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from meeting_copilot_backend import suggestion_eval

    generator = RecentActionEchoGenerator()
    monkeypatch.setattr(
        suggestion_eval,
        "create_suggestion_generator",
        lambda _: generator,
    )

    results = await suggestion_eval.run("fake")
    deduplication = next(
        result
        for result in results
        if result.scenario_id == "reasoning-recent-suggestion-deduplication"
    )

    assert generator.raw_echoes
    assert deduplication.suggestions == []
    assert all(deduplication.checks.values())
    assert SCENARIO_SET_VERSION == 3
