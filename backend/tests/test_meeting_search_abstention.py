"""Deterministic abstention, accounting, freeze, and DB-safety tests."""

import json

import pytest

from meeting_copilot_backend import main
from meeting_copilot_backend.meeting_search_abstention import (
    AbstentionPolicy,
    gate_metrics,
    gated_hits,
    grouped_gate_metrics,
    semantic_relevance_decision,
)
from meeting_copilot_backend.meeting_search_abstention_dev import HARD_NEGATIVES
from meeting_copilot_backend.meeting_search_m19b import SemanticHit
from meeting_copilot_backend.meeting_search_m19b1_eval import evaluate, validate_freeze


def hit(key: str, score: float) -> SemanticHit:
    return SemanticHit(key, score, f"{key}:artifact:0:0", "artifact")


def test_absolute_threshold_accept_reject_and_boundary() -> None:
    policy = AbstentionPolicy(0.86)
    assert semantic_relevance_decision([hit("A", 0.86)], policy).accepted
    rejected = semantic_relevance_decision([hit("A", 0.8599)], policy)
    assert not rejected.accepted and rejected.reason == "below_threshold"
    assert gated_hits([hit("A", 0.8599)], policy) == []


def test_margin_and_tie_behavior_are_explicit() -> None:
    policy = AbstentionPolicy(0.80, 0.02)
    assert semantic_relevance_decision([hit("A", 0.90), hit("B", 0.87)], policy).accepted
    tied = semantic_relevance_decision([hit("A", 0.90), hit("B", 0.90)], policy)
    assert tied.margin == 0 and tied.reason == "below_margin"
    assert not tied.accepted


def test_zero_one_candidate_behavior() -> None:
    policy = AbstentionPolicy(0.86, 0.02)
    assert semantic_relevance_decision([], policy).reason == "no_candidate"
    single = semantic_relevance_decision([hit("A", 0.90)], policy)
    assert single.accepted and single.margin is None


def test_hard_negative_fixture_and_answerable_candidate() -> None:
    assert len(HARD_NEGATIVES) == 16
    assert all(not query.relevant and query.kind == "no_answer_hard" for query in HARD_NEGATIVES)
    assert not semantic_relevance_decision(
        [hit("topic_only", 0.82)], AbstentionPolicy(0.86)
    ).accepted
    assert semantic_relevance_decision([hit("correct", 0.90)], AbstentionPolicy(0.86)).accepted


def test_gate_never_reorders_semantic_meetings() -> None:
    hits = [hit("B", 0.90), hit("A", 0.88), hit("C", 0.87)]
    assert gated_hits(hits, AbstentionPolicy(0.86)) == hits
    assert gated_hits(hits, AbstentionPolicy(0.91)) == []


def test_no_answer_and_false_abstention_metrics() -> None:
    rows = [
        {"language": "en", "kind": "exact", "relevant": ["A"], "found": ["A"], "accepted": True},
        {"language": "en", "kind": "paraphrase", "relevant": ["B"], "found": [], "accepted": False},
        {
            "language": "ru",
            "kind": "no_answer_hard",
            "relevant": [],
            "found": [],
            "accepted": False,
        },
        {
            "language": "ru",
            "kind": "no_answer_hard",
            "relevant": [],
            "found": ["C"],
            "accepted": True,
        },
    ]
    total = gate_metrics(rows)
    assert total["hit_at_1"] == 0.5
    assert total["false_abstention_rate"] == 0.5
    assert total["accepted_answer_rate"] == 0.5
    assert total["no_answer_abstention_rate"] == 0.5
    assert total["no_answer_false_positive_rate"] == 0.5
    grouped = grouped_gate_metrics(rows)
    assert grouped["by_language"]["en"]["false_abstention_rate"] == 0.5
    assert grouped["by_language"]["ru"]["no_answer_abstention_rate"] == 0.5
    assert grouped["by_category"]["paraphrase"]["false_abstention_rate"] == 1


def test_frozen_policy_and_blind_manifest_sha() -> None:
    manifest, policy, instance = validate_freeze()
    assert manifest["meeting_count"] == 30 and manifest["query_count"] == 54
    assert manifest["hard_negative_count"] == 16
    assert len(manifest["dataset_sha256"]) == 64
    assert manifest["frozen_policy_sha256"] == policy["policy_sha256"]
    assert instance == AbstentionPolicy(0.86)


def test_changed_policy_or_manifest_is_rejected(monkeypatch, tmp_path) -> None:
    from meeting_copilot_backend import meeting_search_m19b1_eval

    manifest, policy, _ = validate_freeze()
    policy["top1_threshold"] = 0.82
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    monkeypatch.setattr(meeting_search_m19b1_eval, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="changed after freeze"):
        validate_freeze()
    monkeypatch.undo()
    manifest["dataset_sha256"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(meeting_search_m19b1_eval, "MANIFEST_PATH", path)
    with pytest.raises(ValueError, match="changed after freeze"):
        validate_freeze()


@pytest.mark.anyio
async def test_normal_dev_db_rejected_before_engine_creation(monkeypatch) -> None:
    def forbidden_engine(*args, **kwargs):
        raise AssertionError("engine must not be created")

    monkeypatch.setattr(
        "meeting_copilot_backend.meeting_search_m19b1_eval.create_async_engine", forbidden_engine
    )
    with pytest.raises(ValueError, match=r"\*_test"):
        await evaluate("postgresql+asyncpg://localhost/meeting_copilot")


def test_production_search_route_stays_lexical() -> None:
    routes = [route for route in main.app.routes if route.path == "/api/meetings/search"]
    assert len(routes) == 1
    assert "search_meetings" in routes[0].endpoint.__code__.co_names
    assert "meeting_search_m19b1_eval" not in routes[0].endpoint.__code__.co_names
