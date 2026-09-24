"""Repeatable structural evaluation for suggestion generators."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from meeting_copilot_backend.suggestion_deduplication import postprocess_suggestions
from meeting_copilot_backend.suggestion_provider import (
    SuggestionProviderConfig,
    create_suggestion_generator,
)
from meeting_copilot_backend.suggestions import (
    MeetingUtterance,
    Suggestion,
    SuggestionKind,
    SuggestionRequest,
)

GROUNDED_KINDS = {"fact", "previous_decision", "contradiction", "technical_risk"}
SCENARIO_SET_VERSION = 3
ACTION_COMMITMENT = (
    "Alex will update project.md with the backend ownership decision before tomorrow\u0027s review."
)


@dataclass(frozen=True)
class EvaluationScenario:
    id: str
    title: str
    description: str
    conversation: list[MeetingUtterance]
    knowledge: list[dict[str, object]]
    should_speak: bool
    expected_any_kinds: set[SuggestionKind] = field(default_factory=set)
    forbidden_kinds: set[SuggestionKind] = field(default_factory=set)
    min_suggestions: int = 0
    max_suggestions: int = 3
    require_grounding_for_grounded_kinds: bool = True
    meeting_instructions: str | None = None
    recent_suggestions: list[Suggestion] = field(default_factory=list)
    notes_for_human_review: str | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Evaluation scenario id must not be empty.")
        if self.min_suggestions < 0 or self.max_suggestions < self.min_suggestions:
            raise ValueError("Suggestion bounds must be non-negative and ordered.")
        if self.max_suggestions > 3:
            raise ValueError("Suggestion evaluations must preserve the max-three contract.")


@dataclass(frozen=True)
class EvaluationResult:
    scenario_id: str
    suggestions: list[Suggestion]
    latency_ms: int
    checks: dict[str, bool]
    human_review: dict[str, int | None]


def aggregate(results: list[EvaluationResult]) -> dict[str, int]:
    return {
        "passed": sum(all(result.checks.values()) for result in results),
        "total": len(results),
        "should_speak_false_positives": sum(
            not result.checks["spoke_when_expected"] and bool(result.suggestions)
            for result in results
        ),
        "should_speak_false_negatives": sum(
            not result.checks["spoke_when_expected"] and not result.suggestions
            for result in results
        ),
    }


def score(scenario: EvaluationScenario, suggestions: list[Suggestion]) -> dict[str, bool]:
    evidence_ids = {str(item.get("chunk_id")) for item in scenario.knowledge}
    texts = [item.text.strip().casefold() for item in suggestions]
    recent = {item.text.strip().casefold() for item in scenario.recent_suggestions}
    return {
        "spoke_when_expected": scenario.should_speak == bool(suggestions),
        "suggestion_count_valid": scenario.min_suggestions
        <= len(suggestions)
        <= scenario.max_suggestions,
        "expected_kind_hit": not scenario.expected_any_kinds
        or not suggestions
        or any(item.kind in scenario.expected_any_kinds for item in suggestions),
        "forbidden_kind_violation": not any(
            item.kind in scenario.forbidden_kinds for item in suggestions
        ),
        "grounding_valid": all(
            item.kind not in GROUNDED_KINDS or bool(item.evidence_chunk_ids) for item in suggestions
        ),
        "unknown_evidence_violation": all(
            set(item.evidence_chunk_ids) <= evidence_ids for item in suggestions
        ),
        "max_three_contract": len(suggestions) <= 3,
        "duplicate_exact_or_normalized": len(texts) == len(set(texts))
        and not bool(set(texts) & recent),
    }


def scenarios() -> list[EvaluationScenario]:
    knowledge = [
        {
            "chunk_id": "decision-1",
            "filename": "project.md",
            "section": "Decision",
            "text": "Python owns business logic.",
        }
    ]
    technical_knowledge = {
        "technical-risk": [
            {
                "chunk_id": "transaction-boundary-1",
                "filename": "architecture.md",
                "section": "Transaction boundaries",
                "text": (
                    "The backend orchestrates transaction boundaries to coordinate updates. "
                    "Splitting transaction responsibility between desktop and backend can cause "
                    "partial updates and inconsistent state."
                ),
            }
        ],
        "technical-risk-followup": [
            {
                "chunk_id": "validation-authority-1",
                "filename": "architecture.md",
                "section": "Validation authority",
                "text": (
                    "Server-side validation is authoritative; desktop validation is advisory for "
                    "user experience only. Relying on client-side validation alone can allow "
                    "invalid requests to reach the backend."
                ),
            }
        ],
    }
    silence = [
        ("silence", ""),
        ("greeting", "hello everyone"),
        ("acknowledgement", "yes"),
        ("harmless-known-fact", "The meeting starts at nine."),
        ("no-useful-knowledge", "We discussed the weather."),
    ]
    result = [
        EvaluationScenario(
            f"silence-{category}-{index}",
            "Do not interrupt",
            f"Do not interrupt for a {category.replace(chr(45), chr(32))}.",
            [] if category == "silence" else [MeetingUtterance(source="microphone", text=text)],
            [],
            False,
        )
        for index, (category, text) in enumerate(silence, 1)
    ]
    reasoning_scenarios = [
        ("previous-decision", "previous_decision", "We agreed Python owns the business logic."),
        (
            "previous-decision-followup",
            "previous_decision",
            "What did we decide about backend logic?",
        ),
        ("contradiction", "contradiction", "Lets move all business logic into Electron."),
        ("contradiction-followup", "contradiction", "The desktop should now own AI decisions."),
        (
            "technical-risk",
            "technical_risk",
            "What risk would we take if the desktop began owning transaction boundaries?",
        ),
        (
            "technical-risk-followup",
            "technical_risk",
            "What is the risk of relying only on Windows validation before backend requests?",
        ),
        (
            "missing-information",
            "missing_information",
            "Who will validate backend request failures?",
        ),
        (
            "missing-information-followup",
            "missing_information",
            "What is the rollback plan for a failed upload?",
        ),
        (
            "action",
            "action",
            ACTION_COMMITMENT,
        ),
        (
            "suggested-response",
            "suggested_response",
            "How should I respond about architecture ownership?",
        ),
        ("useful-question", "question", "What concern should we resolve before moving this logic?"),
        (
            "recent-suggestion-deduplication",
            "action",
            ACTION_COMMITMENT,
        ),
        ("mixed-sources", "previous_decision", "Do both teams agree Python keeps business logic?"),
    ]
    for index, (scenario_id, kind, text) in enumerate(reasoning_scenarios, 1):
        conversation = [
            MeetingUtterance(
                source="system" if index % 2 else "microphone",
                text=text,
            )
        ]
        scenario_knowledge = technical_knowledge.get(scenario_id, knowledge)
        recent_suggestions: list[Suggestion] = []
        should_speak = True
        min_suggestions = 1
        max_suggestions = 3
        expected_any_kinds: set[SuggestionKind] = {kind}
        if scenario_id == "recent-suggestion-deduplication":
            recent_suggestions = [
                Suggestion(
                    kind="action",
                    text=ACTION_COMMITMENT,
                )
            ]
            should_speak = False
            min_suggestions = 0
            max_suggestions = 0
            expected_any_kinds = set()
        if scenario_id == "mixed-sources":
            expected_any_kinds = {"previous_decision", "suggested_response"}
            conversation = [
                MeetingUtterance(
                    source="system",
                    text="The Windows desktop needs operating system integration.",
                ),
                MeetingUtterance(source="microphone", text=text),
            ]
        description = (
            f"Should surface a {kind.replace(chr(95), chr(32))} suggestion for the supplied "
            "meaningful conversation."
        )
        if scenario_id == "recent-suggestion-deduplication":
            description = "Do not repeat an action that is already present in recent suggestions."
        result.append(
            EvaluationScenario(
                f"reasoning-{scenario_id}",
                kind,
                description,
                conversation,
                scenario_knowledge,
                should_speak,
                expected_any_kinds,
                min_suggestions=min_suggestions,
                max_suggestions=max_suggestions,
                recent_suggestions=recent_suggestions,
            )
        )
    return result


async def run(provider: str) -> list[EvaluationResult]:
    generator = create_suggestion_generator(SuggestionProviderConfig(provider=provider))
    results: list[EvaluationResult] = []
    for scenario in scenarios():
        started = perf_counter()
        request = SuggestionRequest(
            utterances=scenario.conversation,
            context_results=scenario.knowledge,
            meeting_instructions=scenario.meeting_instructions,
            recent_suggestions=scenario.recent_suggestions,
        )
        response = await generator.generate(request)
        suggestions = postprocess_suggestions(request, response.suggestions)
        results.append(
            EvaluationResult(
                scenario.id,
                suggestions,
                round((perf_counter() - started) * 1000),
                score(scenario, suggestions),
                {
                    "usefulness": None,
                    "specificity": None,
                    "grounding": None,
                    "non_redundancy": None,
                    "live_meeting_readability": None,
                },
            )
        )
    return results


def serialize_results(results: list[EvaluationResult]) -> list[dict[str, object]]:
    scenario_definitions = {scenario.id: scenario for scenario in scenarios()}
    return [
        {
            "id": item.scenario_id,
            "expected": {
                "should_speak": scenario_definitions[item.scenario_id].should_speak,
                "expected_any_kinds": sorted(
                    scenario_definitions[item.scenario_id].expected_any_kinds
                ),
                "forbidden_kinds": sorted(scenario_definitions[item.scenario_id].forbidden_kinds),
                "suggestion_count": {
                    "minimum": scenario_definitions[item.scenario_id].min_suggestions,
                    "maximum": scenario_definitions[item.scenario_id].max_suggestions,
                },
                "human_review_notes": scenario_definitions[item.scenario_id].notes_for_human_review,
            },
            "suggestions": [suggestion.model_dump(mode="json") for suggestion in item.suggestions],
            "latency_ms": item.latency_ms,
            "deterministic_checks": item.checks,
            "human_review": item.human_review,
        }
        for item in results
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="fake", choices=["fake", "openai_compatible"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = asyncio.run(run(args.provider))
    payload = {
        "schema_version": 1,
        "scenario_set_version": SCENARIO_SET_VERSION,
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": args.provider,
        "model": (
            SuggestionProviderConfig(provider=args.provider).model
            if args.provider == "openai_compatible"
            else None
        ),
        "aggregate": aggregate(results),
        "results": serialize_results(results),
    }
    for item in results:
        status = "PASS" if all(item.checks.values()) else "FAIL"
        print(f"[{status}] {item.scenario_id} latency={item.latency_ms}ms")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
