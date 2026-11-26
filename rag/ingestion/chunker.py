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


def _split_sentences(text: str) -> List[str]:
    """Naive sentence splitter that keeps sentence-ending punctuation."""
    # Split on sentence-ending punctuation followed by whitespace/EOL.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences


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
        Soft maximum characters per chunk.  A single sentence longer than
        ``chunk_size`` is still emitted as its own chunk (it cannot be split
        without breaking a sentence).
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

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) <= chunk_size:
            current = f"{current} {sentence}"
        else:
            # Emit the current chunk first.
            if current:
                _emit(current)
            # Begin a new chunk, seeded with the overlap tail of the previous.
            overlap_tail = current[-chunk_overlap:] if chunk_overlap and current else ""
            current = f"{overlap_tail} {sentence}".strip()
            # If one sentence alone exceeds chunk_size, emit the portion that
            # fits and keep the remainder for the next chunk so we never drop
            # text, while still respecting the size bound as much as possible.
            if len(current) > chunk_size:
                _emit(current[:chunk_size])
                current = current[chunk_size:]

    if current:
        _emit(current)

    return chunks


__all__ = ["Chunk", "chunk_text"]
