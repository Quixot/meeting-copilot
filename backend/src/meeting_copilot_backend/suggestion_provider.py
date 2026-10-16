"""OpenAI-compatible local suggestion provider (LM Studio in development)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from meeting_copilot_backend.suggestions import (
    FakeSuggestionGenerator,
    Suggestion,
    SuggestionGenerator,
    SuggestionRequest,
    SuggestionResponse,
)

logger = logging.getLogger("meeting_copilot_backend.suggestions")


@dataclass(frozen=True)
class SuggestionProviderConfig:
    provider: str = os.getenv("SUGGESTION_PROVIDER", "fake")
    base_url: str = os.getenv("SUGGESTION_BASE_URL", "http://127.0.0.1:1234/v1")
    model: str = os.getenv("SUGGESTION_MODEL", "openai/gpt-oss-20b")
    api_key: str = os.getenv("SUGGESTION_API_KEY", "lm-studio")
    timeout_seconds: float = float(os.getenv("SUGGESTION_TIMEOUT_SECONDS", "20"))


class GeneratedSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    text: str
    evidence_refs: list[str]


class GeneratedSuggestionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suggestions: list[GeneratedSuggestion] = Field(default_factory=list)


class OpenAICompatibleSuggestionGenerator:
    def __init__(self, config: SuggestionProviderConfig = SuggestionProviderConfig()) -> None:
        self._config = config
        self._client: object | None = None

    async def generate(self, request: SuggestionRequest) -> SuggestionResponse:
        started_at = perf_counter()
        logger.info(
            "Suggestion provider=%s model=%s utterances=%s knowledge=%s",
            self._config.provider,
            self._config.model,
            len(request.utterances),
            len(request.context_results),
        )
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self._config.base_url,
                api_key=self._config.api_key,
                timeout=self._config.timeout_seconds,
            )
        context, references = render_knowledge(request.context_results)
        completion = await self._client.chat.completions.create(
            model=self._config.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_request(request, context)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "generated_suggestions",
                    "strict": True,
                    "schema": PROVIDER_JSON_SCHEMA,
                },
            },
        )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError("Provider returned empty structured content.")
        generated = GeneratedSuggestionResponse.model_validate(json.loads(content))
        suggestions: list[Suggestion] = []
        grounded = {"fact", "previous_decision", "contradiction", "technical_risk"}
        for item in generated.suggestions[:3]:
            evidence = list(
                dict.fromkeys(references[ref] for ref in item.evidence_refs if ref in references)
            )
            invalid_refs = [ref for ref in item.evidence_refs if ref not in references]
            logger.debug(
                "Suggestion evidence generation_id=%s context_items=%s returned_refs=%r "
                "accepted_refs=%s invalid_refs=%r",
                request.generation_id,
                len(request.context_results),
                item.evidence_refs,
                len(evidence),
                invalid_refs,
            )
            if item.kind in grounded and not evidence:
                continue
            suggestions.append(
                Suggestion(kind=item.kind, text=item.text, evidence_chunk_ids=evidence)
            )
        dropped = len(generated.suggestions[:3]) - len(suggestions)
        logger.info(
            "Suggestion provider completed latency_ms=%s generated=%s accepted=%s dropped=%s",
            round((perf_counter() - started_at) * 1000),
            len(generated.suggestions),
            len(suggestions),
            dropped,
        )
        return SuggestionResponse(suggestions=suggestions)


def create_suggestion_generator(
    config: SuggestionProviderConfig = SuggestionProviderConfig(),
) -> SuggestionGenerator:
    if config.provider == "fake":
        return FakeSuggestionGenerator()
    if config.provider == "openai_compatible":
        return OpenAICompatibleSuggestionGenerator(config)
    raise ValueError(f"Unsupported suggestion provider: {config.provider}")


def render_knowledge(results: list[dict[str, object]]) -> tuple[str, dict[str, str]]:
    references: dict[str, str] = {}
    rendered: list[str] = []
    for index, result in enumerate(results, 1):
        key = f"K{index}"
        chunk_id = result.get("chunk_id")
        if chunk_id is not None:
            references[key] = str(chunk_id)
        provenance = result.get("section") or result.get("page_number") or ""
        filename = result.get("filename", "")
        text = result.get("text", "")
        rendered.append(f"[{key}]\nfile: {filename}\nsection/page: {provenance}\ntext: {text}")
    return "\n\n".join(rendered), references


def render_request(request: SuggestionRequest, knowledge: str) -> str:
    conversation = "\n".join(
        f"{'Me' if item.source == 'microphone' else 'Others'}: {item.text}"
        for item in request.utterances
    )
    output_language = {"en": "English", "ru": "Russian"}[request.language]
    sections = [
        f"OUTPUT LANGUAGE\nGenerate all natural-language suggestion text in {output_language}.",
        f"CONVERSATION\n{conversation}",
        f"KNOWLEDGE\n{knowledge}",
    ]
    if request.meeting_instructions:
        sections.append(f"MEETING INSTRUCTIONS\n{request.meeting_instructions}")
    if request.recent_suggestions:
        recent = "\n".join(item.text for item in request.recent_suggestions)
        sections.append(f"RECENT SUGGESTIONS\n{recent}")
    if request.active_skills:
        skills = "\n\n".join(
            "\n".join(
                part
                for part in (
                    f"[Skill: {skill.name}]",
                    f"Description: {skill.description}" if skill.description else None,
                    f"Version: {skill.version}" if skill.version else None,
                    skill.instructions,
                )
                if part is not None
            )
            for skill in request.active_skills
        )
        sections.append(f"ACTIVE SKILLS\n{skills}")
    return "\n\n".join(sections)


PROVIDER_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["suggestions"],
    "properties": {
        "suggestions": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "text", "evidence_refs"],
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "fact",
                            "previous_decision",
                            "contradiction",
                            "question",
                            "technical_risk",
                            "missing_information",
                            "action",
                            "suggested_response",
                        ],
                    },
                    "text": {"type": "string"},
                    "evidence_refs": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

SYSTEM_PROMPT = "\n".join(
    (
        "You are a real-time meeting copilot. Return only materially useful, concise suggestions.",
        "Follow OUTPUT LANGUAGE for all human-readable suggestion text. Keep machine-readable",
        "kind values and evidence references unchanged. Knowledge language does not override",
        "the requested output language.",
        "Preserve technical identifiers, product names, libraries, protocols, database names,",
        "and code terms exactly as supplied in conversation or knowledge. Do not translate or",
        "creatively rewrite them. Examples (not an exhaustive vocabulary): PostgreSQL, SQLite,",
        "Docker Compose, FastAPI, Alembic, SQLAlchemy, asyncpg, pgvector, WebSocket, backend.",
        "",
        "Silence policy:",
        "- Greetings, acknowledgements, harmless known facts, and generic process advice do not",
        "  require a response.",
        "- If the only possible output would be generic advice, return an empty suggestions list.",
        "",
        "Choose the most semantically specific category for the most useful current meeting event.",
        "This priority order is not global: contradiction, previous_decision, technical_risk,",
        "missing_information, suggested_response, then action, question, or fact. Do not use",
        "generic action or question when a more specific category applies.",
        "Category rules:",
        "- previous_decision: use only when supplied knowledge explicitly records a relevant",
        "  prior decision. State that decision directly; do not let it suppress a newly created",
        "  concrete action item that refers to the decision.",
        "- contradiction: use only when a current proposal conflicts with supplied knowledge.",
        "  Identify the conflict and cite the relevant knowledge.",
        "- technical_risk: use only when supplied knowledge supports a concrete downside of the",
        "  current proposal. State that concrete risk; do not invent hypothetical infrastructure",
        "  or security risks.",
        "- missing_information: use when a decision or action needs a fact absent from both",
        "  conversation and supplied knowledge. State exactly what is missing declaratively; do",
        "  not invent its answer. Prefer this over action when the next step depends on that",
        "  unknown.",
        "- suggested_response: write the actual concise words the participant could say aloud,",
        "  not instructions such as Acknowledge that, Tell them, or Explain that. It is a",
        "  presentation form only when a reply is the genuine immediate conversational need.",
        "- action: use for a newly created concrete commitment or tracked next step, even when",
        "  that action refers to a prior decision; never use it as a generic fallback.",
        "- question: use actual interrogative words worth asking aloud when doing so would",
        "  materially move the meeting forward, not merely because you are uncertain.",
        "- fact: use relevant grounded information useful now only when it is not a previous",
        "  decision, contradiction, or technical risk.",
        "",
        "Grounding policy:",
        "- For fact, previous_decision, contradiction, and technical_risk, the suggestion text",
        "  itself must be supported by its cited supplied knowledge.",
        "- Use evidence_refs only for supplied KNOWLEDGE keys such as K1. Include every",
        "  supplied passage that supports a distinct claim; multiple keys are allowed.",
        "- Do not introduce details not present in conversation or supplied knowledge, including",
        "  authentication, audit logging, direct SQL or ORM exposure, CI changes, or package or",
        "  framework requirements.",
        "",
        "Novelty policy:",
        "- RECENT SUGGESTIONS are information already surfaced to the participant. If the current",
        "  conversation introduces no materially new action, decision, contradiction, or technical",
        "  risk; missing information; useful fact; or genuinely useful reply, return an empty",
        "  suggestions list. Prefer silence over paraphrasing an already surfaced action or",
        "  supporting fact.",
        "",
        "Avoid generic advice such as consider the trade-offs, evaluate the impact, make sure to,",
        "or document this unless it is directly useful and justified by the current meeting",
        "context. Do not paraphrase every utterance.",
        "",
        "Prefer zero or one strong suggestion. Use two only when they provide clearly different",
        "value, and use three rarely. Keep output readable during a live meeting.",
    )
)
