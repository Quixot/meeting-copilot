"""Standalone, provider-neutral ASR repair contract. No live pipeline wiring."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from meeting_copilot_backend.stt_terminology import CORE_GLOSSARY

Language = Literal["en", "ru"]
ChangeType = Literal["text_edit", "phonetic", "domain_term", "punctuation", "casing", "morphology"]
ProposalStatus = Literal["unchanged", "accepted", "policy_rejected"]
_TOKEN_PATTERN = re.compile(r"\w+|\s+|[^\w\s]", re.UNICODE)


def normalized_text(text: str) -> str:
    """Ignore casing, punctuation, whitespace, and Russian ё/е for target matching."""
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


class RepairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    raw_text: str
    language: Language
    domain_vocabulary: tuple[str, ...] = CORE_GLOSSARY

    @model_validator(mode="after")
    def validate_request(self) -> RepairRequest:
        if not self.raw_text.strip():
            raise ValueError("raw_text must not be empty")
        if not self.domain_vocabulary or any(not term.strip() for term in self.domain_vocabulary):
            raise ValueError("domain_vocabulary must contain nonempty terms")
        return self


class RepairChange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=True)

    from_text: str = Field(alias="from")
    to_text: str = Field(alias="to")
    type: ChangeType

    @model_validator(mode="after")
    def validate_change(self) -> RepairChange:
        if self.from_text == self.to_text:
            raise ValueError("change from/to must differ")
        return self


@dataclass(frozen=True)
class _EditSpan:
    from_text: str
    to_text: str
    target_start: int
    target_end: int


def _diff_spans(raw_text: str, repaired_text: str) -> list[_EditSpan]:
    source = list(_TOKEN_PATTERN.finditer(raw_text))
    target = list(_TOKEN_PATTERN.finditer(repaired_text))
    spans: list[_EditSpan] = []
    for tag, source_start, source_end, target_start, target_end in SequenceMatcher(
        None, [item.group() for item in source], [item.group() for item in target], autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        start = target[target_start].start() if target_start < len(target) else len(repaired_text)
        end = target[target_end - 1].end() if target_end > target_start else start
        spans.append(
            _EditSpan(
                from_text="".join(item.group() for item in source[source_start:source_end]),
                to_text="".join(item.group() for item in target[target_start:target_end]),
                target_start=start,
                target_end=end,
            )
        )
    return spans


def derive_changes(raw_text: str, repaired_text: str) -> list[RepairChange]:
    """Describe ordered textual edits without inferring why the speaker said them."""
    return [
        RepairChange(from_text=span.from_text, to_text=span.to_text, type="text_edit")
        for span in _diff_spans(raw_text, repaired_text)
    ]


class RepairResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    raw_text: str
    repaired_text: str
    changed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    changes: list[RepairChange]
    proposal_status: ProposalStatus | None = None
    proposed_repaired_text: str | None = None
    proposed_changed: bool | None = None
    policy_rejection_reason: str | None = None
    non_minimal_edit: bool = False

    @model_validator(mode="after")
    def validate_result(self) -> RepairResult:
        if not self.repaired_text.strip():
            raise ValueError("repaired_text must not be empty")
        if self.changed:
            if self.repaired_text == self.raw_text:
                raise ValueError("changed=true requires repaired_text to differ from raw_text")
            if not self.changes:
                raise ValueError("changed=true requires a change list")
        elif self.changes or self.repaired_text != self.raw_text:
            raise ValueError("changed=false requires no changes and identical repaired_text")
        for change in self.changes:
            if (change.from_text and change.from_text not in self.raw_text) or (
                change.to_text and change.to_text not in self.repaired_text
            ):
                raise ValueError("declared changes must occur in raw and repaired text")
        if self.proposal_status is None:
            self.proposal_status = "accepted" if self.changed else "unchanged"
        if self.proposed_repaired_text is None:
            self.proposed_repaired_text = self.repaired_text
        if self.proposed_changed is None:
            self.proposed_changed = self.changed
        if self.proposal_status == "policy_rejected":
            if (
                self.changed
                or self.proposed_changed is not True
                or self.proposed_repaired_text == self.raw_text
                or not self.policy_rejection_reason
            ):
                raise ValueError(
                    "policy rejection requires an unchanged effective result and reason"
                )
        elif self.proposal_status == "accepted":
            if (
                not self.changed
                or not self.proposed_changed
                or self.proposed_repaired_text != self.repaired_text
            ):
                raise ValueError("accepted proposal must equal the changed effective result")
        elif self.changed or self.proposed_changed or self.proposed_repaired_text != self.raw_text:
            raise ValueError("unchanged proposal must equal the raw text")
        if self.proposal_status != "policy_rejected" and self.policy_rejection_reason is not None:
            raise ValueError("only policy-rejected proposals may have a rejection reason")
        return self


class RepairProposal(BaseModel):
    """Only fields the model decides; raw_text belongs to the application."""

    model_config = ConfigDict(extra="forbid", strict=True)

    repaired_text: str
    changed: bool
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True)
class RepairPolicyDecision:
    accepted: bool
    reason: str | None = None
    non_minimal_edit: bool = False


def _term_matches(text: str, term: str) -> list[re.Match[str]]:
    return list(re.finditer(rf"(?<!\w){re.escape(term)}(?!\w)", text, flags=re.IGNORECASE))


def _overlaps_term(span: _EditSpan, terms: list[tuple[int, int]]) -> bool:
    return any(span.target_start < end and span.target_end > start for start, end in terms)


def evaluate_repair_policy(request: RepairRequest, repaired_text: str) -> RepairPolicyDecision:
    """Accept only evidenced canonical-term restoration; no model or KB access."""
    spans = _diff_spans(request.raw_text, repaired_text)
    if not spans:
        return RepairPolicyDecision(False, "empty_diff")

    restored: list[tuple[int, int]] = []
    has_raw_anchor = False
    for term in CORE_GLOSSARY:
        raw_matches = _term_matches(request.raw_text, term)
        target_matches = _term_matches(repaired_text, term)
        has_raw_anchor |= bool(raw_matches)
        if len(target_matches) <= len(raw_matches):
            continue
        restored.extend(
            (match.start(), match.end())
            for match in target_matches
            if any(
                span.from_text and _overlaps_term(span, [(match.start(), match.end())])
                for span in spans
            )
        )
    if not restored:
        return RepairPolicyDecision(False, "no_new_canonical_term")

    non_minimal = False
    for span in spans:
        if _overlaps_term(span, restored):
            if not span.from_text:
                return RepairPolicyDecision(False, "term_inserted_without_source")
            if span.from_text.casefold() == "content" and not has_raw_anchor:
                return RepairPolicyDecision(False, "insufficient_asr_evidence")
            source_words = list(re.finditer(r"\w+", span.from_text))
            target_words = list(re.finditer(r"\w+", span.to_text))
            if len(source_words) != len(target_words):
                return RepairPolicyDecision(False, "unrelated_lexical_edit")
            for source_word, target_word in zip(source_words, target_words, strict=True):
                target_range = _EditSpan(
                    "",
                    target_word.group(),
                    span.target_start + target_word.start(),
                    span.target_start + target_word.end(),
                )
                if _overlaps_term(target_range, restored):
                    continue
                if normalized_text(source_word.group()) != normalized_text(target_word.group()):
                    return RepairPolicyDecision(False, "unrelated_lexical_edit")
                non_minimal |= source_word.group() != target_word.group()
            non_minimal |= re.sub(r"\w+", "", span.from_text) != re.sub(r"\w+", "", span.to_text)
            continue
        if normalized_text(span.from_text) == normalized_text(span.to_text):
            non_minimal = True
            continue
        return RepairPolicyDecision(False, "unrelated_lexical_edit")
    return RepairPolicyDecision(True, non_minimal_edit=non_minimal)


def apply_repair_policy(request: RepairRequest, proposal: RepairProposal) -> RepairResult:
    """Keep a proposal observable while returning raw text when policy rejects it."""
    changes = derive_changes(request.raw_text, proposal.repaired_text)
    candidate = RepairResult(
        raw_text=request.raw_text,
        repaired_text=proposal.repaired_text,
        changed=proposal.changed,
        confidence=proposal.confidence,
        changes=changes,
    )
    if not proposal.changed:
        return candidate
    decision = evaluate_repair_policy(request, proposal.repaired_text)
    if decision.accepted:
        candidate.non_minimal_edit = decision.non_minimal_edit
        return candidate
    return RepairResult(
        raw_text=request.raw_text,
        repaired_text=request.raw_text,
        changed=False,
        confidence=proposal.confidence,
        changes=[],
        proposal_status="policy_rejected",
        proposed_repaired_text=proposal.repaired_text,
        proposed_changed=True,
        policy_rejection_reason=decision.reason,
        non_minimal_edit=decision.non_minimal_edit,
    )


class TranscriptRepairProvider(Protocol):
    async def repair(self, request: RepairRequest) -> RepairResult: ...


class FakeTranscriptRepairProvider:
    """Identity by default; injectable outcomes make evaluation tests deterministic."""

    def __init__(self, outcomes: dict[str, RepairResult] | None = None) -> None:
        self._outcomes = outcomes or {}

    async def repair(self, request: RepairRequest) -> RepairResult:
        result = self._outcomes.get(request.raw_text)
        if result is None:
            return RepairResult(
                raw_text=request.raw_text,
                repaired_text=request.raw_text,
                changed=False,
                confidence=1.0,
                changes=[],
            )
        validate_source(request, result)
        return apply_repair_policy(
            request,
            RepairProposal(
                repaired_text=result.repaired_text,
                changed=result.changed,
                confidence=result.confidence,
            ),
        )


def validate_source(request: RepairRequest, result: RepairResult) -> None:
    if result.raw_text != request.raw_text:
        raise ValueError("repair result raw_text must equal the immutable input")


@dataclass(frozen=True)
class TranscriptRepairConfig:
    enabled: bool = False
    provider: Literal["fake", "openai_compatible"] = "fake"
    base_url: str = "http://127.0.0.1:1234/v1"
    model: str = "openai/gpt-oss-20b"
    api_key: str = "lm-studio"
    timeout_seconds: float = 20.0

    @classmethod
    def from_env(cls) -> TranscriptRepairConfig:
        raw_enabled = os.getenv("TRANSCRIPT_REPAIR_ENABLED", "false").casefold()
        if raw_enabled not in {"true", "false"}:
            raise ValueError("TRANSCRIPT_REPAIR_ENABLED must be true or false")
        provider = os.getenv("TRANSCRIPT_REPAIR_PROVIDER", "fake")
        if provider not in {"fake", "openai_compatible"}:
            raise ValueError(f"Unsupported transcript repair provider: {provider}")
        timeout = float(os.getenv("TRANSCRIPT_REPAIR_TIMEOUT_SECONDS", "20"))
        if timeout <= 0:
            raise ValueError("TRANSCRIPT_REPAIR_TIMEOUT_SECONDS must be positive")
        return cls(
            enabled=raw_enabled == "true",
            provider=provider,
            base_url=os.getenv("TRANSCRIPT_REPAIR_BASE_URL", cls.base_url),
            model=os.getenv("TRANSCRIPT_REPAIR_MODEL", cls.model),
            api_key=os.getenv("TRANSCRIPT_REPAIR_API_KEY", cls.api_key),
            timeout_seconds=timeout,
        )


SYSTEM_PROMPT = (
    "You repair automatic speech recognition (ASR) transcripts, not answer questions. "
    "The supplied raw_text is immutable input owned by the application: do not return raw_text. "
    "Return only proposed repaired_text, changed, and confidence; the application derives edits. "
    "This is semantic ASR recovery, not copyediting. Repair only ASR errors that materially "
    "damage speaker meaning. Restore canonical project terminology when strongly supported by "
    "the utterance and project vocabulary. Make the SMALLEST possible textual edit. Preserve "
    "all unrelated words exactly. Preserve punctuation exactly unless it is necessary to "
    "recover meaning. Preserve capitalization and style exactly unless part of the corrupted "
    "domain term. Preserve spelling variants outside the repaired span. Do not improve grammar, "
    "translate or transliterate a suspicious word just to make it natural, or replace it with "
    "another non-canonical synonym. If raw text preserves speaker meaning and technical/domain "
    "terms, return it EXACTLY unchanged with changed=false. Do not change punctuation alone, "
    "capitalization alone, grammar/style alone, or wording merely to sound more natural. "
    "Project vocabulary is evidence, never a reason to force a replacement. Preserve the "
    "speaker's intent. Do not answer, add facts, complete unfinished thoughts, add requirements, "
    "or make ambiguous speech more specific. Do not use knowledge base facts. Prefer unchanged "
    "text whenever uncertain. RAW 'Нужно понять сколько живет Axis Token.' GOOD 'Нужно понять "
    "сколько живет access token.' BAD 'Нужно понять, сколько живёт Access Token.' The BAD version "
    "edits punctuation and orthography outside the damaged term. RAW 'Content обращается к "
    "FastAPI после входа пользователя.' GOOD 'Frontend обращается к FastAPI после входа "
    "пользователя.' BAD 'Контент обращается к FastAPI после входа пользователя.' Also leave "
    "'Нужно понять сколько живёт access token.' and 'The backend is built with FastAPI.' exactly "
    "unchanged; do not add a comma. With backend in the vocabulary, 'How do we check that the "
    "pecan is alive?' may become 'How do we check that the backend is alive?'. Return structured "
    "JSON only, without reasoning or commentary."
)


def render_repair_request(request: RepairRequest) -> str:
    return json.dumps(request.model_dump(), ensure_ascii=False)


PROVIDER_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["repaired_text", "changed", "confidence"],
    "properties": {
        "repaired_text": {"type": "string"},
        "changed": {"type": "boolean"},
        "confidence": {"type": "number"},
    },
}


class OpenAICompatibleTranscriptRepairProvider:
    def __init__(self, config: TranscriptRepairConfig) -> None:
        self._config = config
        self._client: object | None = None

    async def repair(self, request: RepairRequest) -> RepairResult:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self._config.base_url,
                api_key=self._config.api_key,
                timeout=self._config.timeout_seconds,
            )
        completion = await self._client.chat.completions.create(
            model=self._config.model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_repair_request(request)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "transcript_repair",
                    "strict": True,
                    "schema": PROVIDER_JSON_SCHEMA,
                },
            },
        )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError("repair provider returned empty structured content")
        proposal = RepairProposal.model_validate_json(content)
        return apply_repair_policy(request, proposal)


def create_repair_provider(config: TranscriptRepairConfig) -> TranscriptRepairProvider:
    if config.provider == "fake":
        return FakeTranscriptRepairProvider()
    if config.provider == "openai_compatible" and config.enabled:
        return OpenAICompatibleTranscriptRepairProvider(config)
    if config.provider == "openai_compatible":
        raise ValueError("Set TRANSCRIPT_REPAIR_ENABLED=true for a real provider evaluation")
    raise ValueError(f"Unsupported transcript repair provider: {config.provider}")
