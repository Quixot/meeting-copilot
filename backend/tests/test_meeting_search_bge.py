"""Deterministic cross-encoder meeting selection and production-boundary tests."""

from pathlib import Path

import pytest

from meeting_copilot_backend import main
from meeting_copilot_backend.meeting_search_bge import MeetingCandidate, select_meeting
from meeting_copilot_backend.meeting_search_bge_analysis import (
    _selection,
    analyze,
    meets_guardrails,
)
from meeting_copilot_backend.meeting_search_bge_eval import DISPUTED, score_development


class FakeScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[list[tuple[str, str]]] = []

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(pairs)
        return self.scores[: len(pairs)]


def candidate(key: str, rank: int, text: str) -> MeetingCandidate:
    return MeetingCandidate(key, rank, f"{key}:transcript:0:0", text)


def test_bge_pair_construction_top1_accept_and_reject() -> None:
    items = [candidate("A", 1, "Accepted raw transcript"), candidate("B", 2, "Other")]
    scorer = FakeScorer([2.5])
    accepted = select_meeting("question", items, scorer, strategy="top1", threshold=2.0)
    assert accepted.selected_meeting == "A"
    assert scorer.calls == [[("question", "Accepted raw transcript")]]
    rejected = select_meeting("question", items, scorer, strategy="top1", threshold=3.0)
    assert rejected.selected_meeting is None


def test_top3_is_one_batch_and_can_select_accepted_top2() -> None:
    items = [candidate("A", 1, "wrong"), candidate("B", 2, "support"), candidate("C", 3, "other")]
    scorer = FakeScorer([-2.0, 3.0, -1.0])
    result = select_meeting("question", items, scorer, strategy="top3", threshold=0.0)
    assert len(scorer.calls) == 1 and len(scorer.calls[0]) == 3
    assert result.selected_meeting == "B" and result.selected_rank == 2


def test_reject_all_and_zero_candidates_abstain() -> None:
    scorer = FakeScorer([-2.0, -3.0, -4.0])
    items = [candidate("A", 1, "a"), candidate("B", 2, "b"), candidate("C", 3, "c")]
    assert (
        select_meeting("q", items, scorer, strategy="top3", threshold=0.0).selected_meeting is None
    )
    scorer.calls.clear()
    assert select_meeting("q", [], scorer, strategy="top3", threshold=0.0).selected_meeting is None
    assert scorer.calls == []


def test_deterministic_tie_and_duplicate_meeting_handling() -> None:
    items = [
        candidate("B", 1, "first"),
        candidate("B", 2, "duplicate"),
        candidate("A", 3, "second"),
    ]
    scorer = FakeScorer([2.0, 2.0])
    result = select_meeting("q", items, scorer, strategy="top3", threshold=0.0)
    assert scorer.calls == [[("q", "first"), ("q", "second")]]
    assert result.selected_meeting == "B"
    assert len(result.candidates) == 2


def test_invalid_scores_fail_closed() -> None:
    with pytest.raises(ValueError, match="finite"):
        select_meeting(
            "q",
            [candidate("A", 1, "a")],
            FakeScorer([float("nan")]),
            strategy="top1",
            threshold=0.0,
        )


def test_disputed_annotation_is_explicit_and_historical_source_is_read_only() -> None:
    assert DISPUTED == {("m19b1_observed", "T49")}
    path = Path("backend/src/meeting_copilot_backend/meeting_search_m19b1_data.py")
    before = path.read_bytes()
    score_development(
        [
            {
                "query": "q",
                "relevant": ["A"],
                "candidates": [{"meeting_key": "A", "text": "passage"}],
            }
        ],
        FakeScorer([1.0]),
    )
    assert path.read_bytes() == before


def test_development_scoring_does_not_require_database(monkeypatch) -> None:
    monkeypatch.delenv("KB_TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://invalid/meeting_copilot")
    rows = [
        {
            "query": "q",
            "relevant": ["A"],
            "candidates": [{"meeting_key": "A", "text": "passage"}],
        }
    ]
    report = score_development(rows, FakeScorer([1.0]))
    assert report["queries"][0]["candidates"][0]["bge_score"] == 1.0


def test_production_search_remains_lexical() -> None:
    routes = [route for route in main.app.routes if route.path == "/api/meetings/search"]
    assert len(routes) == 1
    assert "search_meetings" in routes[0].endpoint.__code__.co_names
    assert "meeting_search_bge" not in routes[0].endpoint.__code__.co_names


def test_development_analysis_excludes_disputed_case_and_accounts_for_languages() -> None:
    def row(key: str, language: str, relevant: list[str], score: float, disputed=False) -> dict:
        return {
            "dataset": "m19b1_observed",
            "id": key,
            "language": language,
            "kind": "no_answer" if not relevant else "exact",
            "query": key,
            "relevant": relevant,
            "disputed": disputed,
            "e5_found": ["A"],
            "candidates": [
                {
                    "meeting_key": "A",
                    "e5_rank": 1,
                    "chunk_id": "A:transcript:0:0",
                    "text": "candidate",
                    "bge_score": score,
                    "meeting_relevant": "A" in relevant,
                }
            ],
        }

    rows = [
        row("E1", "en", ["A"], 1.0),
        row("E2", "en", [], -5.0),
        row("R1", "ru", ["A"], -5.0),
        row("R2", "ru", [], -5.0),
        row("T49", "ru", [], 10.0, disputed=True),
    ]
    report = analyze(rows, [{"language": "en", "bge_score": 1.0}])
    assert report["query_count"] == 4
    assert report["disputed_excluded"] == [{"dataset": "m19b1_observed", "id": "T49"}]
    threshold = next(item for item in report["strategies"]["A"] if item["threshold"] == 0.0)
    assert threshold["by_language"]["en"]["query_count"] == 2
    assert threshold["by_language"]["ru"]["query_count"] == 2
    assert threshold["overall"]["no_answer_abstention_rate"] == 1.0
    assert threshold["overall"]["false_abstention_rate"] == 0.5
    assert report["guardrails"]["eligible_tested_policies"] == []
    assert report["status"] == "development_only_no_selected_policy"


def test_policy_stop_rule_requires_both_safety_and_answerable_retention() -> None:
    assert meets_guardrails(
        {
            "no_answer_abstention_rate": 0.9,
            "false_abstention_rate": 0.15,
        }
    )
    assert not meets_guardrails(
        {
            "no_answer_abstention_rate": 0.9,
            "false_abstention_rate": 0.26,
        }
    )
    assert not meets_guardrails(
        {
            "no_answer_abstention_rate": 0.8,
            "false_abstention_rate": 0.1,
        }
    )


def test_top1_analysis_uses_its_own_one_pair_score() -> None:
    row = {
        "query": "q",
        "candidates": [
            {
                "meeting_key": "A",
                "e5_rank": 1,
                "chunk_id": "A:transcript:0:0",
                "text": "passage",
                "bge_score": -3.0,
                "bge_top1_score": -2.0,
            }
        ],
    }
    assert _selection(row, "A", -2.5) == "A"
    assert _selection(row, "B", -2.5) is None
