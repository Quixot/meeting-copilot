"""Separate reusable behavioral Skill definitions; never Knowledge Base content."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from meeting_copilot_backend.knowledge_models import Skill

MAX_SKILL_BYTES = 64 * 1024
MAX_ACTIVE_SKILLS = 3


class DuplicateSkillError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedSkill:
    name: str
    description: str | None
    version: str | None
    instructions: str
    source_filename: str
    content_sha256: str


@dataclass(frozen=True)
class ActiveSkill:
    id: str
    name: str
    description: str | None
    version: str | None
    instructions: str


def parse_skill(filename: str, data: bytes) -> ParsedSkill:
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() != ".md":
        raise ValueError("Skills must be Markdown (.md) files.")
    if len(data) > MAX_SKILL_BYTES:
        raise ValueError("Skill exceeds the 64 KiB upload limit.")
    try:
        content = data.decode("utf-8").replace("\r\n", "\n").strip()
    except UnicodeDecodeError as error:
        raise ValueError("Skill must be valid UTF-8 Markdown.") from error
    metadata: dict[str, object] = {}
    body = content
    if content.startswith("---\n"):
        end = content.find("\n---", 4)
        if end < 0:
            raise ValueError("Skill front matter is missing its closing delimiter.")
        try:
            loaded = yaml.safe_load(content[4:end]) or {}
        except yaml.YAMLError as error:
            raise ValueError("Skill front matter is not valid YAML.") from error
        if not isinstance(loaded, dict):
            raise ValueError("Skill front matter must be a mapping.")
        metadata = loaded
        body = content[end + 4 :].strip()
    allowed = {"name", "description", "version"}
    for key, value in metadata.items():
        if (
            key not in allowed
            or not isinstance(value, (str, int, float))
            or isinstance(value, bool)
        ):
            raise ValueError(
                "Skill metadata supports only scalar name, description, and version values."
            )
    name = str(metadata.get("name", Path(safe_name).stem)).strip()
    description = str(metadata["description"]).strip() if "description" in metadata else None
    version = str(metadata["version"]).strip() if "version" in metadata else None
    if not name or len(name) > 120:
        raise ValueError("Skill name must be between 1 and 120 characters.")
    if description is not None and len(description) > 500:
        raise ValueError("Skill description must be at most 500 characters.")
    if version is not None and len(version) > 50:
        raise ValueError("Skill version must be at most 50 characters.")
    if not body:
        raise ValueError("Skill instructions must not be empty.")
    if len(body) > 12000:
        raise ValueError("Skill instructions exceed the allowed length.")
    return ParsedSkill(
        name,
        description or None,
        version or None,
        body,
        safe_name,
        hashlib.sha256(content.encode()).hexdigest(),
    )


class SkillService:
    async def upload(self, filename: str, data: bytes, session: AsyncSession) -> Skill:
        parsed = parse_skill(filename, data)
        if await session.scalar(select(Skill).where(Skill.content_sha256 == parsed.content_sha256)):
            raise DuplicateSkillError("An identical Skill already exists.")
        skill = Skill(**parsed.__dict__)
        session.add(skill)
        try:
            await session.commit()
        except IntegrityError as error:
            await session.rollback()
            raise DuplicateSkillError("An identical Skill already exists.") from error
        await session.refresh(skill)
        return skill


async def resolve_skills(ids: list[str], session: AsyncSession) -> tuple[ActiveSkill, ...]:
    if len(ids) > MAX_ACTIVE_SKILLS:
        raise ValueError("At most 3 active Skills are allowed.")
    if not ids:
        return ()
    rows = (await session.scalars(select(Skill).where(Skill.id.in_(ids)))).all()
    by_id = {str(item.id): item for item in rows}
    missing = [item for item in ids if item not in by_id]
    if missing:
        raise ValueError("One or more active Skills no longer exist.")
    return tuple(
        ActiveSkill(
            str(by_id[item].id),
            by_id[item].name,
            by_id[item].description,
            by_id[item].version,
            by_id[item].instructions,
        )
        for item in ids
    )
