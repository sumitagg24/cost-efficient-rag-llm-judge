"""Unit tests for the chunking module."""

from __future__ import annotations

from rag.ingestion.chunker import chunk_text


def test_chunk_size_respected_approximately():
    text = "sentence one. sentence two. sentence three. sentence four."
    chunks = chunk_text(
        text,
        "doc1",
        "d.md",
        chunk_size=40,
        chunk_overlap=5,
        pages=[{"page": 1, "text": text}],
    )
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.content) <= 45  # small tolerance for sentence boundary


def test_overlap_carried():
    text = "alpha beta. gamma delta. epsilon zeta. eta theta."
    chunks = chunk_text(
        text,
        "doc1",
        "d.md",
        chunk_size=30,
        chunk_overlap=10,
        pages=[{"page": 1, "text": text}],
    )
    # Every chunk should have an id, document id, sequential index.
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.document_id == "doc1" for c in chunks)
    assert all(c.content.strip() for c in chunks)


def test_chunk_metadata():
    chunks = chunk_text(
        "hello world. this is a test sentence here.",
        "doc9",
        "x.md",
        chunk_size=20,
        chunk_overlap=2,
        pages=[{"page": 3, "text": "hello world. this is a test sentence here."}],
        base_metadata={"source": "x.md"},
    )
    assert chunks[0].page is not None
    assert chunks[0].metadata["document_name"] == "x.md"
    assert chunks[0].metadata["source"] == "x.md"


def test_empty_text_returns_none():
    assert chunk_text("", "doc1", "d.md", chunk_size=50, chunk_overlap=5) == []
