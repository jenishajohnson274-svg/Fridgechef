"""Document Text Extraction Module — extracts text with page and section metadata from PDF & DOCX."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


class DocumentExtractionError(ValueError):
    """Raised when text cannot be extracted from an uploaded document."""


@dataclass(frozen=True)
class ExtractedSegment:
    """Normalized text unit extracted from a document with citation metadata."""

    text: str
    page: Optional[int]
    section: str
    source_file: str


_SECTION_HEADING_RE = re.compile(
    r"^(?:section|chapter|part|module|topic|unit)\s+[A-Za-z0-9IVX]+(?:[:.\-\s]+.*)?$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*[.)]\s+[A-Z][A-Za-z0-9\s,&/\-()]{2,80}$")
_QA_LINE_RE = re.compile(r"^(?:q(?:uestion)?\s*\d*[:.)]|a(?:nswer)?\s*\d*[:.)])", re.IGNORECASE)


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 95:
        return False
    if _QA_LINE_RE.match(stripped) or stripped.endswith("?"):
        return False
    if _SECTION_HEADING_RE.match(stripped):
        return True
    if _NUMBERED_HEADING_RE.match(stripped):
        return True
    # Short title-cased or all-caps heading without trailing period
    if (
        len(stripped.split()) <= 8
        and not stripped.endswith((".", ",", ";", ":"))
        and (stripped.isupper() or stripped.istitle())
    ):
        return True
    return False


def _clean_text(raw: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.replace("\r\n", "\n").splitlines()]
    collapsed: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                collapsed.append("")
        else:
            blank_streak = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip()


def extract_pdf(file_path: Path) -> list[ExtractedSegment]:
    """Extract text page-by-page from a PDF document while tracking section headings."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to read PDF file '{file_path.name}': {exc}") from exc

    segments: list[ExtractedSegment] = []
    current_section = "General"

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if not cleaned:
            continue

        # Split page into sub-segments whenever a clear section heading appears
        buffer_lines: list[str] = []
        page_section = current_section

        for line in cleaned.splitlines():
            if _looks_like_heading(line):
                if buffer_lines:
                    seg_text = "\n".join(buffer_lines).strip()
                    if seg_text:
                        segments.append(
                            ExtractedSegment(
                                text=seg_text,
                                page=page_idx,
                                section=page_section,
                                source_file=file_path.name,
                            )
                        )
                    buffer_lines = []
                current_section = line.strip()
                page_section = current_section
            else:
                buffer_lines.append(line)

        if buffer_lines:
            seg_text = "\n".join(buffer_lines).strip()
            if seg_text:
                segments.append(
                    ExtractedSegment(
                        text=seg_text,
                        page=page_idx,
                        section=page_section,
                        source_file=file_path.name,
                    )
                )

    if not segments:
        raise DocumentExtractionError(
            "No extractable text was found in the PDF. Ensure the PDF contains selectable text (not scanned images)."
        )
    return segments


def _iter_docx_blocks(doc: DocxDocument):
    """Yield Paragraph and Table objects in document reading order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _paragraph_has_page_break(paragraph: Paragraph) -> bool:
    xml_str = paragraph._p.xml
    return 'w:type="page"' in xml_str or "lastRenderedPageBreak" in xml_str


def extract_docx(file_path: Path) -> list[ExtractedSegment]:
    """Extract paragraphs and tables from a DOCX document with heading/section tracking."""
    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to read DOCX file '{file_path.name}': {exc}") from exc

    segments: list[ExtractedSegment] = []
    current_section = "General"
    current_page = 1
    buffer_lines: list[str] = []

    def flush_buffer(page_num: int, section_name: str) -> None:
        nonlocal buffer_lines
        text = "\n".join(buffer_lines).strip()
        if text:
            segments.append(
                ExtractedSegment(
                    text=text,
                    page=page_num,
                    section=section_name,
                    source_file=file_path.name,
                )
            )
        buffer_lines = []

    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            if _paragraph_has_page_break(block) and buffer_lines:
                flush_buffer(current_page, current_section)
                current_page += 1
            elif _paragraph_has_page_break(block):
                current_page += 1

            text = _clean_text(block.text)
            if not text:
                continue

            style_name = (block.style.name or "").lower() if block.style else ""
            is_heading = "heading" in style_name or "title" in style_name or _looks_like_heading(text)

            if is_heading:
                flush_buffer(current_page, current_section)
                current_section = text
            else:
                buffer_lines.append(text)
        elif isinstance(block, Table):
            row_texts: list[str] = []
            for row in block.rows:
                cells = [_clean_text(cell.text) for cell in row.cells]
                non_empty = [c for c in cells if c]
                if non_empty:
                    row_texts.append(" | ".join(non_empty))
            if row_texts:
                buffer_lines.append("\n".join(row_texts))

    flush_buffer(current_page, current_section)

    if not segments:
        raise DocumentExtractionError("No readable text was found in the DOCX document.")
    return segments


def extract_document(file_path: Path) -> list[ExtractedSegment]:
    """Dispatch text extraction based on file extension (.pdf or .docx)."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(file_path)
    if ext == ".docx":
        return extract_docx(file_path)
    raise DocumentExtractionError(f"Unsupported document extension: {ext}")
