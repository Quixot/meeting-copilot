import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

from meeting_copilot_backend.context_retrieval import (
    ContextRetrievalConfig,
    MeetingContextRetriever,
)
from meeting_copilot_backend.retrieval_query_eval import (
    Category,
    QueryCase,
    Strategy,
    aggregate,
    build_query,
    build_report,
    evaluate_case,
    has_referential_signal,
    is_elliptical_followup,
    load_manifest,
    main,
    query_context_policy_success,
    query_context_reason_v2,
)
from meeting_copilot_backend.transcription import TranscriptResult

MANIFEST = Path(__file__).parents[1] / "data/retrieval_query_eval/manifest.jsonl"
AUTH = "orion_07_authentication.txt"
HEALTH = "orion_09_health.txt"


def case(**overrides: object) -> QueryCase:
    values: dict[str, object] = {
        "id": "example",
        "language": "en",
        "category": "self_contained",
        "history": ("Earlier topic about backend health",),
        "current": "How long does the access token last?",
        "expected_documents": (AUTH,),
        "expect_no_context": False,
    }
    values.update(overrides)
    values["category"] = Category(values["category"])
    return QueryCase.model_validate(values)


@dataclass(frozen=True)
class Candidate:
    filename: str
    text: str = "Synthetic KB body not for reports"
    similarity: float = 0.7


def test_fixed_manifest_has_38_bilingual_cases_and_all_categories() -> None:
    cases = load_manifest(MANIFEST)
    assert len(cases) == 38
    assert Counter(item.language for item in cases) == {"en": 19, "ru": 19}
    assert set(item.category for item in cases) == set(Category)
    assert Counter(item.category for item in cases) == {
        Category.SELF_CONTAINED: 10,
        Category.COREFERENCE_REQUIRED: 6,
        Category.SAME_TOPIC_FOLLOWUP: 4,
        Category.TOPIC_SWITCH: 6,
        Category.STALE_CONTEXT_NO_ANSWER: 4,
        Category.AMBIGUOUS_WITHOUT_CONTEXT: 4,
        Category.LONGER_HISTORY_RECENT_TOPIC: 4,
    }


@pytest.mark.parametrize(
    "lines",
    [
        "",
        "not-json",
        '{"id":"x"}',
        "{}",
    ],
)
def test_invalid_manifest_rejected(tmp_path: Path, lines: str) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text(lines, encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(path)


def test_duplicate_manifest_id_and_unsupported_label_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    line = case().model_dump_json()
    path.write_text(line + "\n" + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id"):
        load_manifest(path)
    malformed = json.loads(line)
    malformed["expected_documents"] = ["fictional.txt"]
    path.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="document labels"):
        load_manifest(path)


def test_query_strategies_preserve_order_and_rolling_window() -> None:
    item = case(
        history=("old auth topic", "recent health topic", "immediate health note"),
        current="What endpoint does it use?",
    )
    assert build_query(item, Strategy.CURRENT_ONLY) == "What endpoint does it use?"
    assert build_query(item, Strategy.CURRENT_PLUS_PREVIOUS) == (
        "immediate health note What endpoint does it use?"
    )
    assert build_query(item, Strategy.CURRENT_ROLLING) == (
        "recent health topic immediate health note What endpoint does it use?"
    )
    assert build_query(item, Strategy.REFERENTIAL_PREVIOUS) == (
        "immediate health note What endpoint does it use?"
    )
    assert build_query(case(), Strategy.REFERENTIAL_PREVIOUS) == (
        "How long does the access token last?"
    )


def test_v1_query_policy_is_unchanged_by_v2() -> None:
    elliptical = next(item for item in load_manifest(MANIFEST) if item.id == "follow_ru_limit")
    assert build_query(elliptical, Strategy.REFERENTIAL_PREVIOUS) == elliptical.current
    assert build_query(elliptical, Strategy.REFERENTIAL_PREVIOUS_V2) == (
        elliptical.history[-1] + " " + elliptical.current
    )
    direct = case(current="What does it return?", category=Category.COREFERENCE_REQUIRED)
    assert build_query(direct, Strategy.REFERENTIAL_PREVIOUS) == build_query(
        direct, Strategy.REFERENTIAL_PREVIOUS_V2
    )


@pytest.mark.parametrize(
    "text,language",
    [
        ("And how many are returned?", "en"),
        ("And how long?", "en"),
        ("And where?", "en"),
        ("И сколько документов возвращается по умолчанию?", "ru"),
        ("А сколько по умолчанию?", "ru"),
        ("А где?", "ru"),
    ],
)
def test_v2_detects_short_coordinated_ellipses(text: str, language: str) -> None:
    assert is_elliptical_followup(text, language)


@pytest.mark.parametrize(
    "text,language",
    [
        ("And which database stores durable application data?", "en"),
        ("And where does MinIO store uploaded files?", "en"),
        ("И какой endpoint используется для проверки health?", "ru"),
        ("А где MinIO хранит загруженные файлы?", "ru"),
        ("И сколько записей хранит PostgreSQL?", "ru"),
        ("And what should we discuss next?", "en"),
        ("А что дальше обсудим?", "ru"),
    ],
)
def test_v2_rejects_explicit_topics_and_generic_continuations(text: str, language: str) -> None:
    assert not is_elliptical_followup(text, language)


def test_v2_reason_requires_history_and_preserves_direct_reference() -> None:
    no_history = case(history=(), current="And how many are returned?")
    assert query_context_reason_v2(no_history) == "current_only"
    assert build_query(no_history, Strategy.REFERENTIAL_PREVIOUS_V2) == no_history.current
    direct = case(current="What does it return?")
    assert query_context_reason_v2(direct) == "direct_reference"
    elliptical = case(current="And how many are returned?")
    assert query_context_reason_v2(elliptical) == "elliptical_followup"
    assert query_context_policy_success(elliptical, build_query(elliptical, Strategy.CURRENT_ONLY))


@pytest.mark.anyio
async def test_rolling_query_matches_production_retriever() -> None:
    item = case(
        history=(
            "old access token question",
            "recent backend health discussion",
            "immediate health endpoint question",
        ),
        current="What endpoint does it use?",
    )
    observed: list[str] = []

    async def search(query: str, limit: int) -> list[object]:
        observed.append(query)
        return []

    async def emit(event: dict[str, object]) -> None:
        return None

    retriever = MeetingContextRetriever(
        object(),
        emit,
        ContextRetrievalConfig(debounce_seconds=0, query_strategy="current_rolling"),
        search,
    )
    for utterance in (*item.history, item.current):
        retriever.add(TranscriptResult("system", utterance, "en", 1000, 10, 0.01))
    for _ in range(4):
        await asyncio.sleep(0)
    assert observed[-1] == build_query(item, Strategy.CURRENT_ROLLING)


@pytest.mark.parametrize("text", ["It lives here", "What about this?", "They use the same one"])
def test_english_referential_signals(text: str) -> None:
    assert has_referential_signal(text, "en")


@pytest.mark.parametrize(
    "text", ["Что это значит?", "Можно сделать его дольше?", "А как насчёт них?"]
)
def test_russian_referential_signals(text: str) -> None:
    assert has_referential_signal(text, "ru")


@pytest.mark.parametrize(
    "text,language",
    [("The access token expires", "en"), ("Где хранится MinIO?", "ru"), ("itemized", "en")],
)
def test_referential_negative_detection(text: str, language: str) -> None:
    assert not has_referential_signal(text, language)


@pytest.mark.anyio
async def test_candidate_scores_and_final_context_are_separate_from_body() -> None:
    async def search(query: str, limit: int) -> list[Candidate]:
        assert limit == 5
        return [Candidate(HEALTH, similarity=0.91), Candidate(AUTH, similarity=0.67)]

    async def score(pairs: list[tuple[str, str]]) -> list[float]:
        assert len(pairs) == 2
        return [-2.1, -1.7]

    row = await evaluate_case(case(), Strategy.CURRENT_ONLY, search, score)
    assert row["final_context_documents"] == [AUTH]
    assert row["passed"] is True
    assert [candidate["accepted"] for candidate in row["e5_candidates"]] == [False, True]
    assert row["e5_candidates"][0]["similarity"] == 0.91
    assert row["e5_candidates"][0]["relevance_score"] == -2.1
    assert "Synthetic KB body" not in json.dumps(row)


@pytest.mark.anyio
async def test_no_context_and_stale_topic_bleed_are_scored() -> None:
    async def search(query: str, limit: int) -> list[Candidate]:
        return [Candidate(HEALTH)]

    async def accepted(pairs: list[tuple[str, str]]) -> list[float]:
        return [-1.0]

    async def rejected(pairs: list[tuple[str, str]]) -> list[float]:
        return [-2.0]

    no_answer = case(
        category="stale_context_no_answer",
        current="What should we have for lunch?",
        expected_documents=(),
        expect_no_context=True,
        stale_documents=(HEALTH,),
    )
    bleed = await evaluate_case(no_answer, Strategy.CURRENT_ROLLING, search, accepted)
    clear = await evaluate_case(no_answer, Strategy.CURRENT_ONLY, search, rejected)
    assert bleed["failure_classification"] == "stale_topic_bleed"
    assert clear["failure_classification"] == "pass"
    assert aggregate([bleed])["false_positive_context_rate"] == 1
    assert aggregate([clear])["no_context_precision"] == 1


@pytest.mark.anyio
async def test_relevance_false_negative_is_not_retrieval_miss() -> None:
    async def search(query: str, limit: int) -> list[Candidate]:
        return [Candidate(AUTH)]

    async def score(pairs: list[tuple[str, str]]) -> list[float]:
        return [-2.0987]

    row = await evaluate_case(case(), Strategy.CURRENT_ONLY, search, score)
    assert row["failure_classification"] == "relevance_false_negative"
    assert row["final_context_documents"] == []


@pytest.mark.anyio
async def test_v2_reason_and_policy_score_are_case_level_diagnostics() -> None:
    item = next(item for item in load_manifest(MANIFEST) if item.id == "follow_ru_limit")

    async def search(query: str, limit: int) -> list[Candidate]:
        return [Candidate("orion_11_search_limit.txt")]

    async def score(pairs: list[tuple[str, str]]) -> list[float]:
        return [0.3]

    v1 = await evaluate_case(item, Strategy.REFERENTIAL_PREVIOUS, search, score)
    v2 = await evaluate_case(item, Strategy.REFERENTIAL_PREVIOUS_V2, search, score)
    assert v1["query_context_reason"] is None
    assert v1["query_context_policy_success"] is False
    assert v2["query_context_reason"] == "elliptical_followup"
    assert v2["query_context_policy_expected"] == "previous_and_current"
    assert v2["query_context_policy_success"] is True
    assert v2["query_context_diagnostic"] is None


@pytest.mark.anyio
async def test_report_contains_per_strategy_and_category_metrics() -> None:
    async def search(query: str, limit: int) -> list[Candidate]:
        return [Candidate(AUTH)]

    async def score(pairs: list[tuple[str, str]]) -> list[float]:
        return [-1.2]

    item = case()
    rows = [await evaluate_case(item, strategy, search, score) for strategy in Strategy]
    report = build_report([item], list(Strategy), rows, MANIFEST)
    assert report["case_count"] == 1
    assert set(report["metrics"]) == {item.value for item in Strategy}
    assert report["metrics"]["current_only"]["overall"]["expected_context_hit_rate"] == 1
    assert report["metrics"]["current_only"]["overall"]["query_context_policy_success_rate"] == 1
    assert report["metrics"]["current_only"]["per_category"]["self_contained"]["pass_rate"] == 1
    assert report["decision"] == "measurement_only_no_automatic_production_selection"


def test_help_and_dry_run_do_not_initialize_models_or_db(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("real benchmark must not run")

    monkeypatch.setattr(
        "meeting_copilot_backend.retrieval_query_eval.run_real_benchmark", forbidden
    )
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0
    assert "--dry-run" in capsys.readouterr().out
    main(["--dry-run", "--manifest", str(MANIFEST), "--all-strategies"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["case_count"] == 38
    assert len(payload["queries"]) == 38 * 5
