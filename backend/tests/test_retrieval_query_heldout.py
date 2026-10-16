import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from meeting_copilot_backend.retrieval_query_eval import (
    ORION_FILENAMES,
    Category,
    Strategy,
    build_report,
    evaluate_case,
    load_manifest,
    main,
)

DATA = Path(__file__).parents[1] / "data/retrieval_query_eval"
HELDOUT = DATA / "heldout_manifest.jsonl"
DEVELOPMENT = DATA / "manifest.jsonl"
FROZEN_SHA256 = "55257c7fbabd883235f6e5e0547d3a00d74639d3eb0abbfb0c89ee3d11b3894c"
EXPECTED_CATEGORIES = {
    Category.SELF_CONTAINED: 6,
    Category.COREFERENCE_REQUIRED: 6,
    Category.SAME_TOPIC_FOLLOWUP: 4,
    Category.TOPIC_SWITCH: 6,
    Category.STALE_CONTEXT_NO_ANSWER: 4,
    Category.AMBIGUOUS_WITHOUT_CONTEXT: 4,
    Category.LONGER_HISTORY_RECENT_TOPIC: 2,
}


def normalized_pair(case: object) -> tuple[tuple[str, ...], str]:
    def normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().casefold()

    return tuple(normalize(turn) for turn in case.history), normalize(case.current)


def test_frozen_manifest_counts_order_annotations_and_sha256() -> None:
    cases = load_manifest(HELDOUT)
    metadata = json.loads(HELDOUT.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert len(cases) == 32
    assert [case.id for case in cases] == [f"h{index:02}" for index in range(1, 33)]
    assert Counter(case.language for case in cases) == {"en": 16, "ru": 16}
    assert Counter(case.category for case in cases) == EXPECTED_CATEGORIES
    assert all(
        Counter(case.language for case in cases if case.category == category)
        == {"en": count // 2, "ru": count // 2}
        for category, count in EXPECTED_CATEGORIES.items()
    )
    assert len({case.id for case in cases}) == 32
    assert all(case.current.strip() for case in cases)
    assert all(
        set((*case.expected_documents, *case.stale_documents)) <= ORION_FILENAMES for case in cases
    )
    assert all(case.expect_no_context != bool(case.expected_documents) for case in cases)
    assert hashlib.sha256(HELDOUT.read_bytes()).hexdigest() == FROZEN_SHA256
    assert metadata["sha256"] == FROZEN_SHA256
    assert metadata["creation_purpose"] == "M15B held-out query-strategy validation"
    assert metadata["freeze_note"] == (
        "Do not modify after baseline evaluation without creating a new dataset version."
    )


def test_no_normalized_duplicate_within_heldout_or_development() -> None:
    heldout = [normalized_pair(case) for case in load_manifest(HELDOUT)]
    development = {normalized_pair(case) for case in load_manifest(DEVELOPMENT)}
    assert len(set(heldout)) == len(heldout)
    assert not (set(heldout) & development)


def test_freeze_mismatch_prevents_evaluation(tmp_path: Path) -> None:
    manifest = tmp_path / HELDOUT.name
    manifest.write_bytes(HELDOUT.read_bytes() + b"\n")
    manifest.with_suffix(".metadata.json").write_bytes(
        HELDOUT.with_suffix(".metadata.json").read_bytes()
    )
    with pytest.raises(ValueError, match="freeze mismatch"):
        load_manifest(manifest)


@pytest.mark.anyio
async def test_failed_elliptical_query_retains_relevance_label_and_context_diagnostic() -> None:
    case = next(case for case in load_manifest(DEVELOPMENT) if case.id == "follow_ru_limit")

    class Candidate:
        filename = "orion_11_search_limit.txt"
        text = "Synthetic body"
        similarity = 0.9

    async def search(query: str, limit: int) -> list[Candidate]:
        return [Candidate()]

    async def score(pairs: list[tuple[str, str]]) -> list[float]:
        return [-2.2]

    current = await evaluate_case(case, Strategy.REFERENTIAL_PREVIOUS, search, score)
    with_history = await evaluate_case(case, Strategy.CURRENT_PLUS_PREVIOUS, search, score)
    assert current["query"] == case.current
    assert current["failure_classification"] == "relevance_false_negative"
    assert current["query_context_diagnostic"] == "insufficient_context"
    assert with_history["failure_classification"] == "relevance_false_negative"
    assert with_history["query_context_diagnostic"] is None


def test_dry_run_and_report_do_not_modify_frozen_manifest(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    before = HELDOUT.read_bytes()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("dry run must not access models or database")

    monkeypatch.setattr(
        "meeting_copilot_backend.retrieval_query_eval.run_real_benchmark", forbidden
    )
    main(["--dry-run", "--all-strategies", "--manifest", str(HELDOUT)])
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["case_count"] == 32
    assert len(dry_run["queries"]) == 160
    report = build_report(load_manifest(HELDOUT), list(Strategy), [], HELDOUT)
    assert report["manifest_sha256"] == FROZEN_SHA256
    assert HELDOUT.read_bytes() == before
