"""Reusable, sentence-aware text chunking.

Splits document text into overlapping chunks while trying to keep sentences
intact.  Every chunk carries document id, chunk id, page number (where
available) and source metadata so retrieval can cite origins precisely.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List, Optional

# Bump whenever the chunking algorithm changes.  Ingestion records this in the
# manifest so re-ingesting with a new chunker cannot silently keep stale
# vectors (content hashes alone only detect source-document edits).
CHUNKER_VERSION = "2"


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    content: str
    page: Optional[int]
    char_count: int
    metadata: dict


def _document_page(chunk_text: str, pages: List[dict]) -> Optional[int]:
    """Best-effort page attribution for a chunk.

    Matches the chunk against page texts by longest common substring heuristic
    (cheap: checks whether the chunk's first sentence appears on a page).
    """
    if not pages:
        return None
    seed = chunk_text[:120].strip()
    if not seed:
        return None
    best_page = None
    best_score = -1
    for page in pages:
        page_text = page.get("text", "")
        score = 0
        for i in range(len(seed) - 1):
            if seed[i : i + 2] in page_text:
                score += 1
        if score > best_score:
            best_score = score
            best_page = page.get("page")
    return best_page if best_score > 0 else None


# Lines that start a new structural unit: markdown headings, bullets,
# numbered list items and table rows.  These are treated as hard boundaries so
# a heading or bullet is never glued onto the middle of the previous sentence.
_STRUCTURAL_RE = re.compile(r"^\s*(#{1,6}\s|[-*\u2022+]\s|\d+[.)]\s|\|)")


def _split_sentences(text: str) -> List[str]:
    """Split into sentence-sized units while respecting document structure.

    Blank lines, markdown headings, bullets, numbered items and table rows are
    hard boundaries; inside a paragraph we split on sentence-ending
    punctuation.  This keeps chunk boundaries on natural text boundaries
    instead of slicing through a heading or a list item.
    """
    units: List[str] = []
    paragraph: List[str] = []

    def _flush_paragraph() -> None:
        if not paragraph:
            return
        joined = " ".join(paragraph).strip()
        paragraph.clear()
        if not joined:
            return
        for part in re.split(r"(?<=[.!?])\s+", joined):
            part = part.strip()
            if part:
                units.append(part)

    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in normalised.split("\n"):
        line = raw_line.strip()
        if not line:
            _flush_paragraph()
            continue
        if _STRUCTURAL_RE.match(line):
            _flush_paragraph()
            units.append(line)
            continue
        paragraph.append(line)

    _flush_paragraph()
    return units


def _split_long_unit(unit: str, max_len: int) -> List[str]:
    """Break an over-long unit at whitespace so no word is ever cut.

    Returns one or more pieces each at most ``max_len`` characters, except when
    a single word is itself longer than ``max_len`` (nothing sensible to do).
    """
    if len(unit) <= max_len:
        return [unit]
    pieces: List[str] = []
    remaining = unit
    while len(remaining) > max_len:
        cut = remaining.rfind(" ", 0, max_len + 1)
        if cut <= 0:
            cut = max_len
        head = remaining[:cut].strip()
        if head:
            pieces.append(head)
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return [p for p in pieces if p]


def _chunk_id(document_id: str, chunk_index: int, content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"chunk_{document_id}_{chunk_index}_{digest}"


def chunk_text(
    text: str,
    document_id: str,
    document_name: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    pages: Optional[List[dict]] = None,
    base_metadata: Optional[dict] = None,
) -> List[Chunk]:
    """Split ``text`` into overlapping, sentence-aware chunks.

    Parameters
    ----------
    text:
        Source text to chunk.
    chunk_size:
        Soft maximum characters per chunk.  A unit longer than ``chunk_size``
        is broken at whitespace boundaries so chunks never cut through a word.
    chunk_overlap:
        Characters carried from the end of one chunk to the start of the next.
    pages:
        Per-page text used to attribute page numbers to chunks.
    base_metadata:
        Extra metadata merged into every chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    pages = pages or []
    base_metadata = base_metadata or {}
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    current = ""
    index = 0

    def _emit(content: str) -> None:
        nonlocal index
        content = content.strip()
        if not content:
            return
        page = _document_page(content, pages)
        metadata = dict(base_metadata)
        metadata.update(
            {
                "document_name": document_name,
                "chunk_index": index,
                "char_count": len(content),
            }
        )
        chunks.append(
            Chunk(
                chunk_id=_chunk_id(document_id, index, content),
                document_id=document_id,
                document_name=document_name,
                chunk_index=index,
                content=content,
                page=page,
                char_count=len(content),
                metadata=metadata,
            )
        )
        index += 1

    for unit in sentences:
        for piece in _split_long_unit(unit, chunk_size):
            if current and len(current) + 1 + len(piece) <= chunk_size:
                current = f"{current} {piece}"
                continue

            # Emit the current chunk first.
            if current:
                _emit(current)

            # Seed the new chunk with as much of the previous tail as fits,
            # starting on a word boundary so overlap never begins mid-word.
            overlap_tail = ""
            if chunk_overlap and current:
                room = max(0, chunk_size - len(piece) - 1)
                take = min(chunk_overlap, room, len(current))
                if take > 0:
                    tail = current[-take:]
                    if " " in tail and not tail.startswith(" "):
                        tail = tail[tail.index(" ") + 1 :]
                    overlap_tail = tail.strip()

            current = f"{overlap_tail} {piece}".strip() if overlap_tail else piece
            if len(current) > chunk_size:
                current = piece

    if current:
        _emit(current)

    return chunks


__all__ = ["Chunk", "chunk_text"]
