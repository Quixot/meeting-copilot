from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class SkillResponse(BaseModel):
    id: UUID
    name: str
    description: str | None
    version: str | None
    source_filename: str
    created_at: datetime


class SkillDetailResponse(SkillResponse):
    instructions: str
