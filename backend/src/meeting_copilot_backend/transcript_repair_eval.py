"""Text-only semantic transcript repair evaluation; never touches the live pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from meeting_copilot_backend.transcript_repair import (
    RepairRequest,
    RepairResult,
    TranscriptRepairConfig,
    TranscriptRepairProvider,
    create_repair_provider,
    derive_changes,
    normalized_text,
)

DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[2] / "data/transcript_repair_eval/manifest.jsonl"
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2] / "data/transcript_repair_eval/results/report.json"
)
Category = Literal["required_repair", "correct_domain", "ordinary_control", "ambiguous"]


class RepairCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    language: Literal["en", "ru"]
    category: Category
    raw: str
    expected: str

    @model_validator(mode="after")
    def validate_case(self) -> RepairCase:
        if not self.id.strip() or not self.raw.strip() or not self.expected.strip():
            raise ValueError("id, raw, and expected must be nonempty")
        equal = normalized_text(self.raw) == normalized_text(self.expected)
        if (self.category == "required_repair") == equal:
            raise ValueError("required repairs must differ; controls must preserve raw semantics")
        return self


def load_manifest(path: Path) -> list[RepairCase]:
    cases: list[RepairCase] = []
    ids: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = RepairCase.model_validate_json(line)
            if case.id in ids:
                raise ValueError(f"duplicate case id {case.id}")
            ids.add(case.id)
            cases.append(case)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    if not cases:
        raise ValueError("repair evaluation manifest must not be empty")
    return cases


def _score_result(case: RepairCase, result: RepairResult) -> dict[str, object]:
    if result.raw_text != case.raw:
        raise ValueError("repair result raw_text must equal the manifest raw text")
    expected_edits = derive_changes(case.raw, result.repaired_text)
    trace_valid = [(edit.from_text, edit.to_text) for edit in result.changes] == [
        (edit.from_text, edit.to_text) for edit in expected_edits
    ]
    exact = result.repaired_text == case.expected
    normalized = normalized_text(result.repaired_text) == normalized_text(case.expected)
    material_change = normalized_text(result.repaired_text) != normalized_text(case.raw)
    allowed_tokens = Counter(normalized_text(case.raw).split()) | Counter(
        normalized_text(case.expected).split()
    )
    novel_tokens = Counter(normalized_text(result.repaired_text).split()) - allowed_tokens
    unsupported = list(novel_tokens.elements())
    wrong_semantic_change = (
        material_change
        and not normalized
        and (case.category != "required_repair" or bool(novel_tokens))
    )
    unnecessary_surface_change = (
        case.category != "required_repair"
        and result.repaired_text != case.raw
        and not material_change
    )
    target_preserved = (
        normalized if case.category == "required_repair" else result.repaired_text == case.raw
    )
    passed = target_preserved and trace_valid and not unsupported
    if unsupported:
        reason = "unsupported_addition"
    elif not trace_valid:
        reason = "undeclared_or_inconsistent_change"
    elif wrong_semantic_change:
        reason = "wrong_semantic_change"
    elif unnecessary_surface_change:
        reason = "unnecessary_surface_change"
    elif not normalized and case.category == "required_repair":
        reason = "missed_repair"
    elif not normalized:
        reason = "control_changed"
    else:
        reason = "pass"
    return {
        "id": case.id,
        "language": case.language,
        "category": case.category,
        "raw": case.raw,
        "repaired": result.repaired_text,
        "expected": case.expected,
        "changed": result.changed,
        "confidence": result.confidence,
        "changes": [change.model_dump(by_alias=True) for change in result.changes],
        "passed": passed,
        "reason": reason,
        "exact_target_match": exact,
        "normalized_target_match": normalized,
        "change_trace_valid": trace_valid,
        "unsupported_additions": unsupported,
        "wrong_semantic_change": wrong_semantic_change,
        "unnecessary_surface_change": unnecessary_surface_change,
    }


def score_case(case: RepairCase, result: RepairResult) -> dict[str, object]:
    effective = _score_result(case, result)
    proposed_text = result.proposed_repaired_text or result.repaired_text
    proposed_changed = (
        result.proposed_changed if result.proposed_changed is not None else result.changed
    )
    proposal = RepairResult(
        raw_text=case.raw,
        repaired_text=proposed_text,
        changed=proposed_changed,
        confidence=result.confidence,
        changes=derive_changes(case.raw, proposed_text),
    )
    proposed = _score_result(case, proposal)
    effective.update(
        {
            "model_proposed_repaired_text": proposed_text,
            "model_changed": proposed_changed,
            "proposal_status": result.proposal_status,
            "policy_rejection_reason": result.policy_rejection_reason,
            "non_minimal_edit": result.non_minimal_edit,
            "proposed_changes": proposed["changes"],
            "proposal_passed": proposed["passed"],
            "proposal_reason": proposed["reason"],
            "proposal_unsupported_additions": proposed["unsupported_additions"],
            "proposal_wrong_semantic_change": proposed["wrong_semantic_change"],
            "proposal_exact_target_match": proposed["exact_target_match"],
            "proposal_normalized_target_match": proposed["normalized_target_match"],
        }
    )
    return effective


def _rate(rows: list[dict[str, object]], key: str = "passed") -> dict[str, int | float]:
    passed = sum(bool(row[key]) for row in rows)
    return {"passed": passed, "total": len(rows), "rate": passed / len(rows) if rows else 0.0}


def build_report(
    cases: list[RepairCase], results: list[RepairResult], *, provider: str, manifest: Path
) -> dict[str, object]:
    if len(cases) != len(results):
        raise ValueError("one repair result is required per case")
    rows = [score_case(case, result) for case, result in zip(cases, results, strict=True)]
    groups = {
        category: [row for row in rows if row["category"] == category]
        for category in ("required_repair", "correct_domain", "ordinary_control", "ambiguous")
    }
    unsafe = any(row["unsupported_additions"] or row["wrong_semantic_change"] for row in rows)
    unsafe |= any(not row["passed"] for row in rows if row["category"] != "required_repair")
    repair_rate = _rate(groups["required_repair"])["rate"]
    if unsafe:
        decision = "unsafe"
    elif repair_rate >= 0.8:
        decision = "strong_win"
    elif repair_rate > 0:
        decision = "mixed"
    else:
        decision = "no_benefit"
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest),
        "provider": provider,
        "decision": decision,
        "metrics": {
            "required_repair_success": _rate(groups["required_repair"]),
            "correct_text_preservation": _rate(groups["correct_domain"]),
            "ordinary_control_preservation": _rate(groups["ordinary_control"]),
            "ambiguous_case_preservation": _rate(groups["ambiguous"]),
            "unsupported_additions": sum(bool(row["unsupported_additions"]) for row in rows),
            "wrong_semantic_changes": sum(bool(row["wrong_semantic_change"]) for row in rows),
            "unnecessary_surface_changes": sum(
                bool(row["unnecessary_surface_change"]) for row in rows
            ),
            "policy_accepted_repairs": sum(row["proposal_status"] == "accepted" for row in rows),
            "policy_rejected_repairs": sum(
                row["proposal_status"] == "policy_rejected" for row in rows
            ),
            "unsafe_proposals_blocked": sum(
                row["proposal_status"] == "policy_rejected"
                and (
                    bool(row["proposal_unsupported_additions"])
                    or bool(row["proposal_wrong_semantic_change"])
                    or (row["category"] != "required_repair" and not row["proposal_passed"])
                )
                for row in rows
            ),
            "non_minimal_accepted_proposals": sum(
                row["proposal_status"] == "accepted" and bool(row["non_minimal_edit"])
                for row in rows
            ),
            "exact_repaired_target_match": {
                "matched": sum(bool(row["exact_target_match"]) for row in rows),
                "total": len(rows),
                "rate": sum(bool(row["exact_target_match"]) for row in rows) / len(rows),
            },
            "normalized_repaired_target_match": {
                "matched": sum(bool(row["normalized_target_match"]) for row in rows),
                "total": len(rows),
                "rate": sum(bool(row["normalized_target_match"]) for row in rows) / len(rows),
            },
        },
        "proposal_metrics": {
            "required_repair_success": _rate(groups["required_repair"], "proposal_passed"),
            "correct_text_preservation": _rate(groups["correct_domain"], "proposal_passed"),
            "ordinary_control_preservation": _rate(groups["ordinary_control"], "proposal_passed"),
            "ambiguous_case_preservation": _rate(groups["ambiguous"], "proposal_passed"),
            "unsupported_additions": sum(
                bool(row["proposal_unsupported_additions"]) for row in rows
            ),
            "wrong_semantic_changes": sum(
                bool(row["proposal_wrong_semantic_change"]) for row in rows
            ),
            "exact_repaired_target_match": {
                "matched": sum(bool(row["proposal_exact_target_match"]) for row in rows),
                "total": len(rows),
                "rate": sum(bool(row["proposal_exact_target_match"]) for row in rows) / len(rows),
            },
            "normalized_repaired_target_match": {
                "matched": sum(bool(row["proposal_normalized_target_match"]) for row in rows),
                "total": len(rows),
                "rate": sum(bool(row["proposal_normalized_target_match"]) for row in rows)
                / len(rows),
            },
        },
        "cases": rows,
        "review_note": (
            "Token additions and target mismatches are deterministic flags; a human must review "
            "whether any fluent repair invents facts or changes intent before adoption."
        ),
    }


async def run(cases: list[RepairCase], provider: TranscriptRepairProvider) -> list[RepairResult]:
    results: list[RepairResult] = []
    for case in cases:
        request = RepairRequest(raw_text=case.raw, language=case.language)
        result = await provider.repair(request)
        if result.raw_text != case.raw:
            raise ValueError(f"{case.id}: provider altered immutable raw text")
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--provider", choices=("fake", "openai_compatible"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate cases without creating a provider"
    )
    args = parser.parse_args(argv)
    cases = load_manifest(args.manifest)
    if args.dry_run:
        print(f"Dry run: validated {len(cases)} cases in {args.manifest}; no provider called")
        return
    config = TranscriptRepairConfig.from_env()
    if args.provider is not None:
        config = replace(config, provider=args.provider)
    provider = create_repair_provider(config)
    results = asyncio.run(run(cases, provider))
    report = build_report(cases, results, provider=config.provider, manifest=args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Decision: {report['decision']}; report: {args.output}")


if __name__ == "__main__":
    main()
