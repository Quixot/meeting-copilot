"""Pure analysis of observed development BGE pairs; no model or database access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meeting_copilot_backend.meeting_search_bge import MeetingCandidate, select_meeting

THRESHOLDS = (-10.0, -8.0, -6.0, -4.0, -3.5, -3.0, -2.75, -2.5, -1.8, 0.0)
MIN_NO_ANSWER_ABSTENTION = 0.90
MAX_ANSWERABLE_FALSE_ABSTENTION = 0.15


class RecordedScorer:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return self.scores[: len(pairs)]


def _selection(row: dict, strategy: str, threshold: float) -> str | None:
    candidates = [
        MeetingCandidate(item["meeting_key"], item["e5_rank"], item["chunk_id"], item["text"])
        for item in row["candidates"]
    ]
    scores = [
        item.get("bge_top1_score", item["bge_score"]) if strategy == "A" else item["bge_score"]
        for item in row["candidates"]
    ]
    return select_meeting(
        row["query"],
        candidates,
        RecordedScorer(scores),
        strategy="top1" if strategy == "A" else "top3",
        threshold=threshold,
    ).selected_meeting


def query_metrics(rows: list[dict], strategy: str, threshold: float) -> dict:
    answerable = [row for row in rows if row["relevant"]]
    no_answer = [row for row in rows if not row["relevant"]]
    selected = [(row, _selection(row, strategy, threshold)) for row in rows]

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    positives = [(row, key) for row, key in selected if row["relevant"]]
    negatives = [(row, key) for row, key in selected if not row["relevant"]]
    return {
        "query_count": len(rows),
        "answerable_count": len(answerable),
        "no_answer_count": len(no_answer),
        "hit_at_1": rate(sum(key in row["relevant"] for row, key in positives), len(positives)),
        "answerable_acceptance_rate": rate(
            sum(key is not None for _row, key in positives), len(positives)
        ),
        "false_abstention_rate": rate(sum(key is None for _row, key in positives), len(positives)),
        "no_answer_abstention_rate": rate(
            sum(key is None for _row, key in negatives), len(negatives)
        ),
        "no_answer_false_positive_rate": rate(
            sum(key is not None for _row, key in negatives), len(negatives)
        ),
    }


def distribution(values: list[float]) -> dict:
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": values[0],
        "q25": values[int(0.25 * (len(values) - 1))],
        "median": values[int(0.50 * (len(values) - 1))],
        "q75": values[int(0.75 * (len(values) - 1))],
        "q90": values[int(0.90 * (len(values) - 1))],
        "max": values[-1],
    }


def pair_metrics(positive: list[dict], negative: list[dict], threshold: float) -> dict:
    tp = sum(item["bge_score"] >= threshold for item in positive)
    fp = sum(item["bge_score"] >= threshold for item in negative)
    return {
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / len(positive) if positive else None,
        "false_positive_rate": fp / len(negative) if negative else None,
        "false_negative_rate": 1 - tp / len(positive) if positive else None,
    }


def reranking_changes(rows: list[dict], threshold: float) -> dict:
    """Compare Top3 decisions with the original ungated E5 Top1 meeting."""
    result = {"wrong_to_correct": 0, "correct_to_wrong": 0, "correct_to_abstain": 0}
    for row in rows:
        if not row["relevant"]:
            continue
        e5_top1 = row["e5_found"][0] if row["e5_found"] else None
        chosen = _selection(row, "B", threshold)
        if e5_top1 not in row["relevant"] and chosen in row["relevant"]:
            result["wrong_to_correct"] += 1
        elif e5_top1 in row["relevant"] and chosen is None:
            result["correct_to_abstain"] += 1
        elif e5_top1 in row["relevant"] and chosen not in row["relevant"]:
            result["correct_to_wrong"] += 1
    return result


def meets_guardrails(metrics: dict) -> bool:
    """Use the stated safety and answerable-retention targets as a stop rule."""
    abstention = metrics["no_answer_abstention_rate"]
    false_abstention = metrics["false_abstention_rate"]
    return (
        abstention is not None
        and false_abstention is not None
        and abstention >= MIN_NO_ANSWER_ABSTENTION
        and false_abstention <= MAX_ANSWERABLE_FALSE_ABSTENTION
    )


def analyze(scored_rows: list[dict], supporting_pairs: list[dict]) -> dict:
    rows = [row for row in scored_rows if not row["disputed"]]
    disputed = [row for row in scored_rows if row["disputed"]]
    negatives = [
        {
            "bge_score": candidate["bge_score"],
            "language": row["language"],
            "kind": row["kind"],
            "id": row["id"],
        }
        for row in rows
        if row["dataset"] == "m19b1_observed"
        for candidate in row["candidates"]
        if not candidate["meeting_relevant"]
    ]
    by_language = {}
    for language in ("en", "ru"):
        by_language[language] = {
            "positive": distribution(
                [item["bge_score"] for item in supporting_pairs if item["language"] == language]
            ),
            "hard_negative": distribution(
                [item["bge_score"] for item in negatives if item["language"] == language]
            ),
        }
    strategies = {}
    for strategy in ("A", "B"):
        strategies[strategy] = [
            {
                "threshold": threshold,
                "overall": query_metrics(rows, strategy, threshold),
                "by_language": {
                    language: query_metrics(
                        [row for row in rows if row["language"] == language], strategy, threshold
                    )
                    for language in ("en", "ru")
                },
                "by_dataset": {
                    dataset: query_metrics(
                        [row for row in rows if row["dataset"] == dataset], strategy, threshold
                    )
                    for dataset in sorted({row["dataset"] for row in rows})
                },
                "by_kind": {
                    kind: query_metrics(
                        [row for row in rows if row["kind"] == kind], strategy, threshold
                    )
                    for kind in sorted({row["kind"] for row in rows})
                },
                "reranking_changes": reranking_changes(rows, threshold)
                if strategy == "B"
                else None,
            }
            for threshold in THRESHOLDS
        ]
    eligible = [
        {"strategy": strategy, "threshold": item["threshold"]}
        for strategy, items in strategies.items()
        for item in items
        if meets_guardrails(item["overall"])
    ]
    return {
        "status": "development_only_no_selected_policy"
        if not eligible
        else "development_candidates",
        "guardrails": {
            "minimum_no_answer_abstention": MIN_NO_ANSWER_ABSTENTION,
            "maximum_answerable_false_abstention": MAX_ANSWERABLE_FALSE_ABSTENTION,
            "eligible_tested_policies": eligible,
        },
        "historical_sets": ["m19a_observed", "m19b_observed", "m19b1_observed"],
        "query_count": len(rows),
        "answerable_count": sum(bool(row["relevant"]) for row in rows),
        "no_answer_count": sum(not row["relevant"] for row in rows),
        "disputed_excluded": [{"dataset": row["dataset"], "id": row["id"]} for row in disputed],
        "pair_counts": {
            "audited_supporting": len(supporting_pairs),
            "hard_candidate_negative": len(negatives),
        },
        "pair_scores": {
            "positive": distribution([item["bge_score"] for item in supporting_pairs]),
            "hard_negative": distribution([item["bge_score"] for item in negatives]),
            "by_language": by_language,
            "thresholds": [
                pair_metrics(supporting_pairs, negatives, threshold) for threshold in THRESHOLDS
            ],
        },
        "strategies": strategies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--supporting", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scored = json.loads(args.scored.read_text(encoding="utf-8"))
    supporting = json.loads(args.supporting.read_text(encoding="utf-8"))
    report = analyze(scored["queries"], supporting["supporting_pairs"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"strategies", "pair_scores"}
            },
            indent=2,
        )
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
