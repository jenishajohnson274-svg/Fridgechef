"""Text Chunking Module — section-aware and sentence-aware chunking with metadata preservation."""

from dataclasses import dataclass
import re
from typing import Optional

from rag.extractor import ExtractedSegment


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable chunk derived from an extracted document segment."""

    chunk_id: str
    text: str
    source_file: str
    page: Optional[int]
    section: str
    chunk_index: int


_QA_START_RE = re.compile(
    r"^(?:Q(?:uestion)?\s*(?:\d+)?\s*[:.\-]\s+|\d+[.)]\s+.*\?|User:\s+)",
    re.IGNORECASE,
)


def _split_into_blocks(text: str) -> list[str]:
    """Group Q&A/example pairs or paragraphs cleanly."""
    lines = text.splitlines()
    blocks: list[str] = []
    current: list[str] = []
    saw_qa = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current and current[-1] != "":
                current.append("")
            continue

        if _QA_START_RE.match(stripped):
            saw_qa = True
            if current:
                block_text = "\n".join(current).strip()
                if block_text:
                    blocks.append(block_text)
                current = []
        current.append(stripped)

    if current:
        block_text = "\n".join(current).strip()
        if block_text:
            blocks.append(block_text)

    if not saw_qa:
        para_blocks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return para_blocks or [text.strip()]
    return blocks


def _split_long_block(block: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an oversized block along sentence/line boundaries with overlap."""
    if len(block) <= max_chars:
        return [block]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", block) if s.strip()]
    if not sentences:
        return [block[i : i + max_chars] for i in range(0, len(block), max(1, max_chars - overlap_chars))]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        add_len = len(sentence) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            joined = " ".join(current).strip()
            chunks.append(joined)
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                if overlap_len + len(prev) + 1 > overlap_chars:
                    break
                overlap_buf.insert(0, prev)
                overlap_len += len(prev) + 1
            current = overlap_buf
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)

        if len(sentence) > max_chars:
            if current:
                chunks.append(" ".join(current).strip())
                current = []
                current_len = 0
            step = max(1, max_chars - overlap_chars)
            for idx in range(0, len(sentence), step):
                chunks.append(sentence[idx : idx + max_chars].strip())
        else:
            current.append(sentence)
            current_len += add_len

    if current:
        chunks.append(" ".join(current).strip())
    return [c for c in chunks if c]


def chunk_segments(
    segments: list[ExtractedSegment],
    max_chars: int = 900,
    overlap_chars: int = 120,
    min_chars: int = 15,
) -> list[DocumentChunk]:
    """Convert extracted document segments into meaningful, section-labeled chunks."""
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for seg in segments:
        section_name = (seg.section or "General").strip()
        blocks = _split_into_blocks(seg.text)

        merged_blocks: list[str] = []
        for block in blocks:
            if (
                merged_blocks
                and not _QA_START_RE.match(block)
                and not _QA_START_RE.match(merged_blocks[-1])
                and len(merged_blocks[-1]) + len(block) + 2 <= max_chars
            ):
                merged_blocks[-1] = f"{merged_blocks[-1]}\n\n{block}"
            else:
                merged_blocks.append(block)

        for block in merged_blocks:
            for piece in _split_long_block(block, max_chars=max_chars, overlap_chars=overlap_chars):
                cleaned = piece.strip()
                if len(cleaned) < min_chars:
                    continue
                # Include section header inside chunk text so recipe/section names improve semantic embeddings
                labeled_text = (
                    f"{section_name}\n{cleaned}"
                    if section_name and not cleaned.lower().startswith(section_name.lower())
                    else cleaned
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"chunk_{chunk_index:04d}",
                        text=labeled_text,
                        source_file=seg.source_file,
                        page=seg.page,
                        section=section_name,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1

    return chunks
