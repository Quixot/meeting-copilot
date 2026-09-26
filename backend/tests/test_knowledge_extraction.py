from io import BytesIO

import pymupdf
from docx import Document as DocxDocument

from meeting_copilot_backend.chunking import ExtractedUnit, chunk_units
from meeting_copilot_backend.embeddings import EmbeddingService
from meeting_copilot_backend.knowledge_service import DocumentIngestionService


class NoopEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]


def service() -> DocumentIngestionService:
    return DocumentIngestionService(EmbeddingService(NoopEmbedder()))


def test_txt_extraction_preserves_text() -> None:
    units = service()._extract("notes.txt", b"A useful source document.")

    assert units == [ExtractedUnit("A useful source document.")]


def test_markdown_extraction_preserves_heading_provenance() -> None:
    units = service()._extract(
        "notes.md",
        b"# Introduction\nFirst paragraph.\n\n## Details\nSecond paragraph.",
    )

    assert [(unit.text, unit.section) for unit in units] == [
        ("First paragraph.", "Introduction"),
        ("Second paragraph.", "Details"),
    ]


def test_docx_extraction_preserves_heading_provenance() -> None:
    document = DocxDocument()
    document.add_heading("First", level=1)
    document.add_paragraph("One")
    document.add_heading("Second", level=1)
    document.add_paragraph("Two")
    buffer = BytesIO()
    document.save(buffer)

    units = service()._extract("notes.docx", buffer.getvalue())

    assert [(unit.text, unit.section) for unit in units] == [
        ("One", "First"),
        ("Two", "Second"),
    ]


def test_pdf_extraction_preserves_page_provenance() -> None:
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "First page")
    pdf.new_page().insert_text((72, 72), "Second page")

    units = service()._extract("notes.pdf", pdf.tobytes())
    chunks = chunk_units(units, size=40, overlap=0)

    assert [unit.page_number for unit in units] == [1, 2]
    assert [chunk.page_number for chunk in chunks] == [1, 2]
    assert [chunk.text for chunk in chunks] == ["First page", "Second page"]


def test_chunking_is_deterministic_with_overlap_and_provenance() -> None:
    unit = ExtractedUnit("one two three four five six seven eight nine", 4, "Overview")

    first = chunk_units([unit], size=15, overlap=4)
    second = chunk_units([unit], size=15, overlap=4)

    assert first == second
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))
    assert all(chunk.page_number == 4 and chunk.section == "Overview" for chunk in first)
    assert first[1].text.startswith(first[0].text[-4:].strip())
