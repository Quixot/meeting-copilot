import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedUnit:
    text: str
    page_number: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class Chunk:
    text: str
    chunk_index: int
    page_number: int | None
    section: str | None


def chunk_units(units: list[ExtractedUnit], size: int = 1200, overlap: int = 160) -> list[Chunk]:
    chunks: list[Chunk] = []
    for unit in units:
        text = re.sub(r"\s+", " ", unit.text).strip()
        start = 0
        while start < len(text):
            end = min(len(text), start + size)
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start + size // 2:
                    end = boundary
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(piece, len(chunks), unit.page_number, unit.section))
            if end == len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks
