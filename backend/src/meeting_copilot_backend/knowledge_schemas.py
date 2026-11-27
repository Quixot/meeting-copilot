from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    id: UUID
    filename: str
    media_type: str
    size_bytes: int
    status: str
    created_at: datetime
    error_message: str | None = None


class DeleteAllDocumentsRequest(BaseModel):
    confirmation: Literal["DELETE ALL"]
    expected_count: int = Field(ge=0)


class DeleteAllDocumentsResponse(BaseModel):
    deleted: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=5, ge=1, le=20)


class SearchResult(BaseModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_index: int
    page_number: int | None
    section: str | None
    text: str
    similarity: float
