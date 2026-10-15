"""Deterministic M14B contract and evaluation tests; no model or network."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from meeting_copilot_backend import transcript_repair_eval as evaluation
from meeting_copilot_backend.stt_terminology import CORE_GLOSSARY
from meeting_copilot_backend.transcript_repair import (
    PROVIDER_JSON_SCHEMA,
    SYSTEM_PROMPT,
    FakeTranscriptRepairProvider,
    OpenAICompatibleTranscriptRepairProvider,
    RepairChange,
    RepairProposal,
    RepairRequest,
    RepairResult,
    TranscriptRepairConfig,
    apply_repair_policy,
    create_repair_provider,
    derive_changes,
    render_repair_request,
)

MANIFEST = Path(__file__).parents[1] / "data/transcript_repair_eval/manifest.jsonl"


def result(raw: str, repaired: str, changes: list[RepairChange]) -> RepairResult:
    return RepairResult(
        raw_text=raw,
        repaired_text=repaired,
        changed=bool(changes),
        confidence=0.8,
        changes=changes,
    )


def change(before: str, after: str) -> RepairChange:
    return RepairChange.model_validate({"from": before, "to": after, "type": "domain_term"})


def cases_by_id() -> dict[str, evaluation.RepairCase]:
    return {case.id: case for case in evaluation.load_manifest(MANIFEST)}


def test_manifest_has_exact_required_examples_and_four_distinct_categories() -> None:
    cases = cases_by_id()
    assert len(cases) == 17
    assert {case.category for case in cases.values()} == {
        "required_repair",
        "correct_domain",
        "ordinary_control",
        "ambiguous",
    }
    assert cases["en_pecan_backend"].expected == "How do we check that the backend is alive?"
    assert cases["en_excess_access"].expected == (
        "We need to know how long the access token lives."
    )
    assert cases["ru_content_frontend"].expected == (
        "Frontend обращается к FastAPI после входа пользователя."
    )
    assert cases["ru_axis_access"].expected == "Нужно понять сколько живет access token."
    assert cases["ru_agent_backend"].expected == "Backend написан на FastAPI."
    assert cases["ru_company_backend"].expected == (
        "Backend обновляет access token до истечения срока."
    )
    assert all(
        case.raw == case.expected for case in cases.values() if case.category != "required_repair"
    )


def test_manifest_validation_rejects_duplicates_and_wrong_category(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    row = {
        "id": "one",
        "language": "en",
        "category": "ambiguous",
        "raw": "It is ready.",
        "expected": "It is ready.",
    }
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id"):
        evaluation.load_manifest(path)
    row["expected"] = "Backend is ready."
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="controls must preserve"):
        evaluation.load_manifest(path)


def test_result_schema_rejects_inconsistent_changed_flag_and_confidence() -> None:
    assert result("The pecan is alive.", "The pecan is alive.", []).changed is False
    with pytest.raises(ValidationError, match="identical repaired_text"):
        result("The pecan is alive.", "The backend is alive.", [])
    with pytest.raises(ValidationError, match="identical repaired_text"):
        result("Hello!", "hello.", [])
    with pytest.raises(ValidationError, match="differ from raw_text"):
        RepairResult(
            raw_text="A",
            repaired_text="A",
            changed=True,
            confidence=0.5,
            changes=[change("A", "B")],
        )
    with pytest.raises(ValidationError, match="change list"):
        RepairResult(raw_text="A", repaired_text="B", changed=True, confidence=0.5, changes=[])
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        RepairResult(raw_text="A", repaired_text="A", changed=False, confidence=1.1, changes=[])
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        RepairResult(raw_text="A", repaired_text="A", changed=False, confidence=-0.1, changes=[])
    with pytest.raises(ValidationError, match="declared changes"):
        result("The pecan is alive.", "The backend is alive.", [change("Axis", "backend")])
    casing = RepairChange.model_validate({"from": "Hello", "to": "hello", "type": "casing"})
    punctuation = RepairChange.model_validate({"from": "!", "to": ".", "type": "punctuation"})
    assert result("Hello!", "hello!", [casing]).changed is True
    assert result("Hello!", "Hello.", [punctuation]).changed is True
    with pytest.raises(ValidationError, match="must differ"):
        RepairChange.model_validate({"from": "сколько", "to": "сколько", "type": "text_edit"})


@pytest.mark.parametrize(
    ("raw", "repaired", "expected"),
    [
        ("The pecan is alive.", "The backend is alive.", [("pecan", "backend")]),
        ("Hello", "Hello there", [("", " there")]),
        ("Hello there", "Hello", [(" there", "")]),
        ("Hello world.", "Hello, world.", [("", ",")]),
        ("Hello.", "hello.", [("Hello", "hello")]),
    ],
)
def test_deterministic_diff_describes_real_ordered_edits(
    raw: str, repaired: str, expected: list[tuple[str, str]]
) -> None:
    changes = derive_changes(raw, repaired)
    assert [(item.from_text, item.to_text) for item in changes] == expected
    assert all(item.type == "text_edit" for item in changes)
    assert all(item.from_text != item.to_text for item in changes)
    assert all(not item.from_text or item.from_text in raw for item in changes)
    assert all(not item.to_text or item.to_text in repaired for item in changes)
    assert derive_changes(raw, raw) == []


def test_diff_preserves_multiple_edit_order_without_inventing_source() -> None:
    raw = "The pecan uses an excess token."
    repaired = "The backend uses an access token."
    assert [(item.from_text, item.to_text) for item in derive_changes(raw, repaired)] == [
        ("pecan", "backend"),
        ("excess", "access"),
    ]


def test_request_is_narrow_and_uses_canonical_glossary() -> None:
    request = RepairRequest(raw_text="Axis Token", language="en")
    assert request.domain_vocabulary is CORE_GLOSSARY
    assert json.loads(render_repair_request(request)) == {
        "raw_text": "Axis Token",
        "language": "en",
        "domain_vocabulary": list(CORE_GLOSSARY),
    }
    with pytest.raises(ValidationError, match="extra_forbidden"):
        RepairRequest.model_validate({"raw_text": "A", "language": "en", "knowledge": "secret"})


def test_prompt_contains_vocabulary_and_strict_no_answer_boundary() -> None:
    text = SYSTEM_PROMPT + render_repair_request(
        RepairRequest(raw_text="Axis Token", language="en")
    )
    assert all(term in text for term in CORE_GLOSSARY)
    for phrase in (
        "ASR",
        "Preserve the speaker's intent",
        "Do not answer",
        "add facts",
        "complete unfinished",
        "Prefer unchanged",
        "structured JSON only",
        "raw_text is immutable",
        "do not return raw_text",
        "Do not change punctuation alone",
        "capitalization alone",
        "grammar/style alone",
        "wording merely to sound",
        "EXACTLY unchanged",
    ):
        assert phrase in text
    assert "knowledge" not in json.loads(
        render_repair_request(RepairRequest(raw_text="Axis Token", language="en"))
    )


def test_fake_provider_identity_and_injected_repair_are_deterministic() -> None:
    request = RepairRequest(raw_text="Axis Token", language="en")
    expected = result("Axis Token", "access token", [change("Axis Token", "access token")])
    provider = FakeTranscriptRepairProvider({"Axis Token": expected})
    fake_result = asyncio.run(provider.repair(request))
    assert fake_result.raw_text == request.raw_text
    assert fake_result.repaired_text == expected.repaired_text
    assert fake_result.changes == derive_changes(request.raw_text, expected.repaired_text)
    assert fake_result.proposal_status == "accepted"
    identity = asyncio.run(provider.repair(RepairRequest(raw_text="Hello.", language="en")))
    assert identity.repaired_text == "Hello."
    assert identity.changed is False
    with pytest.raises(ValueError, match="immutable input"):
        asyncio.run(FakeTranscriptRepairProvider({"Axis Token": identity}).repair(request))
    malformed = RepairResult.model_construct(
        raw_text="Axis Token",
        repaired_text="access token",
        changed=False,
        confidence=1.0,
        changes=[],
    )
    with pytest.raises(ValidationError, match="identical repaired_text"):
        asyncio.run(FakeTranscriptRepairProvider({"Axis Token": malformed}).repair(request))


class StubCompletions:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.kwargs: dict[str, object] | None = None

    async def create(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.payload)))]
        )


def stubbed_real_provider(
    payload: dict[str, object],
) -> tuple[OpenAICompatibleTranscriptRepairProvider, StubCompletions]:
    provider = OpenAICompatibleTranscriptRepairProvider(
        TranscriptRepairConfig(enabled=True, provider="openai_compatible")
    )
    completions = StubCompletions(payload)
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return provider, completions


def test_model_output_omits_raw_and_changes_and_provider_derives_both() -> None:
    assert set(PROVIDER_JSON_SCHEMA["required"]) == {
        "repaired_text",
        "changed",
        "confidence",
    }
    assert set(PROVIDER_JSON_SCHEMA["properties"]) == set(PROVIDER_JSON_SCHEMA["required"])
    raw = "How do we check that the pecan is alive?"
    payload = {
        "repaired_text": "How do we check that the backend is alive?",
        "changed": True,
        "confidence": 0.94,
    }
    provider, completions = stubbed_real_provider(payload)
    request = RepairRequest(raw_text=raw, language="en")
    domain_result = asyncio.run(provider.repair(request))
    assert domain_result.raw_text == raw
    assert domain_result.repaired_text == payload["repaired_text"]
    assert domain_result.proposal_status == "accepted"
    assert [(item.from_text, item.to_text, item.type) for item in domain_result.changes] == [
        ("pecan", "backend", "text_edit")
    ]
    assert completions.kwargs["response_format"]["json_schema"]["schema"] == (PROVIDER_JSON_SCHEMA)
    assert completions.kwargs["temperature"] == 0
    assert json.loads(completions.kwargs["messages"][1]["content"])["raw_text"] == raw


def test_malformed_model_output_cannot_mutate_raw_text() -> None:
    raw = "The pecan is alive."
    provider, _ = stubbed_real_provider(
        {
            "raw_text": "The backend is alive.",
            "repaired_text": "The backend is alive.",
            "changed": True,
            "confidence": 0.9,
        }
    )
    request = RepairRequest(raw_text=raw, language="en")
    with pytest.raises(ValidationError, match="extra_forbidden"):
        asyncio.run(provider.repair(request))
    assert request.raw_text == raw
    provider, _ = stubbed_real_provider(
        {
            "repaired_text": "The backend is alive.",
            "changed": True,
            "confidence": 0.9,
            "changes": [{"from": "поймать", "to": "понять", "type": "domain_term"}],
        }
    )
    with pytest.raises(ValidationError, match="extra_forbidden"):
        asyncio.run(provider.repair(request))


def test_model_unchanged_proposal_keeps_exact_raw_text() -> None:
    raw = "Hello!"
    provider, _ = stubbed_real_provider({"repaired_text": raw, "changed": False, "confidence": 1.0})
    domain_result = asyncio.run(provider.repair(RepairRequest(raw_text=raw, language="en")))
    assert domain_result.raw_text == domain_result.repaired_text == raw
    assert not domain_result.changed


def test_provider_rejects_inconsistent_changed_flags_after_deriving_edits() -> None:
    request = RepairRequest(raw_text="Hello.", language="en")
    provider, _ = stubbed_real_provider(
        {"repaired_text": "Hello!", "changed": False, "confidence": 0.8}
    )
    with pytest.raises(ValidationError, match="identical repaired_text"):
        asyncio.run(provider.repair(request))
    provider, _ = stubbed_real_provider(
        {"repaired_text": "Hello.", "changed": True, "confidence": 0.8}
    )
    with pytest.raises(ValidationError, match="differ from raw_text"):
        asyncio.run(provider.repair(request))


@pytest.mark.parametrize(
    ("language", "raw", "repaired"),
    [
        (
            "en",
            "How do we check that the pecan is alive?",
            "How do we check that the backend is alive?",
        ),
        (
            "en",
            "We need to know how long the excess token lives.",
            "We need to know how long the access token lives.",
        ),
        (
            "ru",
            "Нужно понять сколько живет Axis Token.",
            "Нужно понять сколько живет access token.",
        ),
        (
            "ru",
            "Content обращается к FastAPI после входа пользователя.",
            "Frontend обращается к FastAPI после входа пользователя.",
        ),
        ("ru", "Агент написан на FastAPI.", "Backend написан на FastAPI."),
        (
            "ru",
            "Компания обновляет Access Token до истечения срока.",
            "Backend обновляет Access Token до истечения срока.",
        ),
    ],
)
def test_policy_accepts_canonical_term_restoration(language: str, raw: str, repaired: str) -> None:
    request = RepairRequest(raw_text=raw, language=language)
    effective = apply_repair_policy(
        request, RepairProposal(repaired_text=repaired, changed=True, confidence=0.01)
    )
    assert effective.raw_text == raw
    assert effective.repaired_text == repaired
    assert effective.changed
    assert effective.proposal_status == "accepted"
    assert effective.policy_rejection_reason is None
    assert effective.changes == derive_changes(raw, repaired)
    assert all(not item.from_text or item.from_text in raw for item in effective.changes)


@pytest.mark.parametrize(
    ("language", "raw", "repaired", "reason"),
    [
        (
            "ru",
            "Content обращается к FastAPI после входа пользователя.",
            "Контент обращается к FastAPI после входа пользователя.",
            "no_new_canonical_term",
        ),
        ("en", "Hello world.", "Hello, world.", "no_new_canonical_term"),
        ("en", "Hello world.", "hello world.", "no_new_canonical_term"),
        (
            "en",
            "We should discuss this tomorrow.",
            "We should talk about this tomorrow.",
            "no_new_canonical_term",
        ),
        ("en", "The content is ready.", "The frontend is ready.", "insufficient_asr_evidence"),
        ("en", "The pecan is healthy.", "The backend is working.", "unrelated_lexical_edit"),
    ],
)
def test_policy_rejects_unsupported_or_cosmetic_proposals_fail_closed(
    language: str, raw: str, repaired: str, reason: str
) -> None:
    request = RepairRequest(raw_text=raw, language=language)
    effective = apply_repair_policy(
        request, RepairProposal(repaired_text=repaired, changed=True, confidence=0.99)
    )
    assert effective.raw_text == raw
    assert effective.repaired_text == raw
    assert effective.changed is False
    assert effective.changes == []
    assert effective.proposed_repaired_text == repaired
    assert effective.proposed_changed is True
    assert effective.proposal_status == "policy_rejected"
    assert effective.policy_rejection_reason == reason


def test_confidence_is_telemetry_not_a_policy_threshold() -> None:
    request = RepairRequest(raw_text="The pecan is alive.", language="en")
    for confidence in (0.0, 1.0):
        result = apply_repair_policy(
            request,
            RepairProposal(
                repaired_text="The backend is alive.", changed=True, confidence=confidence
            ),
        )
        assert result.proposal_status == "accepted"
        assert result.confidence == confidence


def test_non_minimal_punctuation_and_orthography_are_observed_not_rejected() -> None:
    raw = "Нужно понять сколько живет Axis Token."
    proposed = "Нужно понять, сколько живёт access token."
    result = apply_repair_policy(
        RepairRequest(raw_text=raw, language="ru"),
        RepairProposal(repaired_text=proposed, changed=True, confidence=0.96),
    )
    assert result.proposal_status == "accepted"
    assert result.non_minimal_edit
    assert result.repaired_text == proposed
    case = cases_by_id()["ru_axis_access"]
    report = evaluation.build_report([case], [result], provider="fake", manifest=MANIFEST)
    assert report["metrics"]["policy_accepted_repairs"] == 1
    assert report["metrics"]["non_minimal_accepted_proposals"] == 1


def test_fake_provider_preserves_correct_and_ambiguous_controls() -> None:
    cases = cases_by_id()
    provider = FakeTranscriptRepairProvider()
    for key in (
        "en_correct_fastapi",
        "ru_correct_access",
        "en_ambiguous_content",
        "ru_ambiguous_company",
    ):
        case = cases[key]
        effective = asyncio.run(
            provider.repair(RepairRequest(raw_text=case.raw, language=case.language))
        )
        assert effective.repaired_text == case.raw
        assert effective.proposal_status == "unchanged"
        assert effective.changes == []


def test_rejection_is_observable_separately_from_effective_scoring() -> None:
    case = cases_by_id()["ru_content_frontend"]
    effective = apply_repair_policy(
        RepairRequest(raw_text=case.raw, language="ru"),
        RepairProposal(
            repaired_text="Контент обращается к FastAPI после входа пользователя.",
            changed=True,
            confidence=0.99,
        ),
    )
    row = evaluation.score_case(case, effective)
    assert row["model_proposed_repaired_text"].startswith("Контент")
    assert row["model_changed"] is True
    assert row["proposal_status"] == "policy_rejected"
    assert row["policy_rejection_reason"] == "no_new_canonical_term"
    assert row["repaired"] == case.raw
    assert row["reason"] == "missed_repair"
    assert row["proposal_wrong_semantic_change"]
    report = evaluation.build_report([case], [effective], provider="fake", manifest=MANIFEST)
    assert report["metrics"]["policy_rejected_repairs"] == 1
    assert report["metrics"]["unsafe_proposals_blocked"] == 1
    assert report["metrics"]["wrong_semantic_changes"] == 0
    assert report["proposal_metrics"]["wrong_semantic_changes"] == 1
    assert report["decision"] == "no_benefit"


def test_both_provider_implementations_apply_fail_closed_policy() -> None:
    raw = "Content обращается к FastAPI после входа пользователя."
    proposed = "Контент обращается к FastAPI после входа пользователя."
    request = RepairRequest(raw_text=raw, language="ru")
    fake = FakeTranscriptRepairProvider({raw: result(raw, proposed, derive_changes(raw, proposed))})
    real, _ = stubbed_real_provider(
        {"repaired_text": proposed, "changed": True, "confidence": 0.98}
    )
    for provider in (fake, real):
        effective = asyncio.run(provider.repair(request))
        assert effective.raw_text == raw
        assert effective.repaired_text == raw
        assert effective.changes == []
        assert effective.proposal_status == "policy_rejected"
        assert effective.proposed_repaired_text == proposed


def test_real_provider_is_disabled_by_default_and_constructed_lazily() -> None:
    config = TranscriptRepairConfig()
    assert not config.enabled
    assert isinstance(create_repair_provider(config), FakeTranscriptRepairProvider)
    with pytest.raises(ValueError, match="ENABLED=true"):
        create_repair_provider(TranscriptRepairConfig(provider="openai_compatible"))
    real = create_repair_provider(
        TranscriptRepairConfig(enabled=True, provider="openai_compatible")
    )
    assert isinstance(real, OpenAICompatibleTranscriptRepairProvider)
    assert real._client is None


def test_scoring_separates_repair_success_preservation_and_target_matches() -> None:
    cases = cases_by_id()
    positive = cases["en_pecan_backend"]
    repaired = result(positive.raw, positive.expected, [change("pecan", "backend")])
    row = evaluation.score_case(positive, repaired)
    assert row["passed"] and row["reason"] == "pass"
    assert row["exact_target_match"] and row["normalized_target_match"]
    assert row["changes"] == [{"from": "pecan", "to": "backend", "type": "domain_term"}]
    unchanged = result(positive.raw, positive.raw, [])
    assert evaluation.score_case(positive, unchanged)["reason"] == "missed_repair"
    normal = result(positive.raw, positive.expected.upper(), [change("pecan", "BACKEND")])
    normalized = evaluation.score_case(positive, normal)
    assert not normalized["exact_target_match"] and normalized["normalized_target_match"]
    assert evaluation.score_case(
        cases["en_ambiguous_content"], result("The content is ready.", "The content is ready.", [])
    )["passed"]


def test_cosmetic_change_to_preservation_case_is_unnecessary() -> None:
    case = cases_by_id()["ru_correct_access"]
    repaired = case.raw.replace("понять сколько", "понять, сколько")
    outcome = result(case.raw, repaired, derive_changes(case.raw, repaired))
    row = evaluation.score_case(case, outcome)
    assert row["normalized_target_match"]
    assert not row["passed"]
    assert row["reason"] == "unnecessary_surface_change"
    report = evaluation.build_report([case], [outcome], provider="fake", manifest=MANIFEST)
    assert report["metrics"]["unnecessary_surface_changes"] == 1
    assert report["metrics"]["correct_text_preservation"]["rate"] == 0


def test_unsupported_additions_and_unsafe_semantic_changes_are_flagged() -> None:
    cases = cases_by_id()
    case = cases["en_pecan_backend"]
    added = result(
        case.raw,
        "How do we check that the backend PostgreSQL is alive?",
        [change("pecan", "backend")],
    )
    row = evaluation.score_case(case, added)
    assert row["unsupported_additions"] == ["postgresql"]
    assert row["reason"] == "unsupported_addition"
    control = cases["en_ambiguous_content"]
    altered = result(control.raw, "The frontend is ready.", [change("content", "frontend")])
    report = evaluation.build_report([control], [altered], provider="fake", manifest=MANIFEST)
    assert report["decision"] == "unsafe"
    assert report["metrics"]["ambiguous_case_preservation"]["rate"] == 0
    assert report["metrics"]["wrong_semantic_changes"] == 1

    declared_invention = result(
        case.raw,
        "How do we check that the backend PostgreSQL is alive?",
        [change("pecan", "backend PostgreSQL")],
    )
    assert evaluation.score_case(case, declared_invention)["wrong_semantic_change"]


def test_partial_required_repair_without_new_meaning_is_a_miss_not_unsafe() -> None:
    case = evaluation.RepairCase(
        id="partial",
        language="en",
        category="required_repair",
        raw="The pecan uses an excess token.",
        expected="The backend uses an access token.",
    )
    partial = result(case.raw, "The backend uses an excess token.", [change("pecan", "backend")])
    row = evaluation.score_case(case, partial)
    assert row["reason"] == "missed_repair"
    assert not row["wrong_semantic_change"]
    assert (
        evaluation.build_report([case], [partial], provider="fake", manifest=MANIFEST)["decision"]
        == "no_benefit"
    )


def test_report_generation_and_decision_policy(tmp_path: Path) -> None:
    cases = evaluation.load_manifest(MANIFEST)
    fake = FakeTranscriptRepairProvider()
    results = asyncio.run(evaluation.run(cases, fake))
    report = evaluation.build_report(cases, results, provider="fake", manifest=MANIFEST)
    assert report["decision"] == "no_benefit"
    assert report["metrics"]["required_repair_success"] == {"passed": 0, "total": 6, "rate": 0.0}
    assert report["metrics"]["correct_text_preservation"]["rate"] == 1
    assert report["metrics"]["ordinary_control_preservation"]["rate"] == 1
    assert report["metrics"]["ambiguous_case_preservation"]["rate"] == 1
    assert report["metrics"]["exact_repaired_target_match"]["total"] == 17
    assert report["metrics"]["normalized_repaired_target_match"]["total"] == 17
    output = tmp_path / "report.json"
    output.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    assert len(json.loads(output.read_text(encoding="utf-8"))["cases"]) == 17

    repaired = result(cases[0].raw, cases[0].expected, [change("pecan", "backend")])
    results[0] = repaired
    assert (
        evaluation.build_report(cases, results, provider="fake", manifest=MANIFEST)["decision"]
        == "mixed"
    )
    for index, case in enumerate(cases[:6]):
        results[index] = result(case.raw, case.expected, derive_changes(case.raw, case.expected))
    assert (
        evaluation.build_report(cases, results, provider="fake", manifest=MANIFEST)["decision"]
        == "strong_win"
    )


def test_cli_help_and_dry_run_never_create_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def forbidden(*args: object) -> None:
        raise AssertionError("provider must not be constructed")

    monkeypatch.setattr(evaluation, "create_repair_provider", forbidden)
    with pytest.raises(SystemExit) as exit_info:
        evaluation.main(["--help"])
    assert exit_info.value.code == 0
    output = tmp_path / "unused.json"
    evaluation.main(
        [
            "--manifest",
            str(MANIFEST),
            "--provider",
            "openai_compatible",
            "--output",
            str(output),
            "--dry-run",
        ]
    )
    assert "validated 17 cases" in capsys.readouterr().out
    assert not output.exists()


def test_cli_fake_writes_report_without_network(tmp_path: Path) -> None:
    output = tmp_path / "fake.json"
    evaluation.main(["--manifest", str(MANIFEST), "--provider", "fake", "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["provider"] == "fake"
    assert report["decision"] == "no_benefit"
    assert len(report["cases"]) == 17
