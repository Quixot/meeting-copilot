"""Fail closed on legacy, mixed, or incompatible chunk vectors (same dimension is insufficient)."""

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from meeting_copilot_backend.embedding_profiles import EmbeddingProfile
from meeting_copilot_backend.knowledge_models import DocumentChunk


class VectorSpaceMismatch(ValueError):
    pass


def vector_metadata(profile: EmbeddingProfile) -> dict[str, str]:
    return {"embedding_space": profile.space_id, "embedding_model": profile.model_id}


async def ensure_vector_space(
    session: AsyncSession, profile: EmbeddingProfile, *, writing: bool = False
) -> None:
    if writing:
        # Serialize ingestion commits, including two differently configured writers on an empty KB.
        await session.execute(text("LOCK TABLE document_chunks IN SHARE ROW EXCLUSIVE MODE"))
    # This SELECT holds ACCESS SHARE to transaction end. Re-embedding takes ACCESS EXCLUSIVE,
    # so it cannot switch spaces between this check and the subsequent search/ingestion.
    mismatch = await session.scalar(
        select(DocumentChunk.id)
        .where(
            DocumentChunk.metadata_["embedding_space"]
            .as_string()
            .is_distinct_from(profile.space_id)
        )
        .limit(1)
    )
    if mismatch is not None:
        raise VectorSpaceMismatch(
            f"KB vectors are untagged or incompatible with {profile.model_id}. "
            "Stop the backend and run meeting-copilot-kb-reembed explicitly for this model."
        )
