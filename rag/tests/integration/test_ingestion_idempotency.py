"""Integration tests for ingestion idempotency and deletion."""

from __future__ import annotations

import os
import tempfile

from rag.embedding import build_embedding_provider
from rag.ingestion.service import IngestionService
from rag.vectordb.chroma import ChromaVectorStore


def _make_tmp_doc(content: str, suffix: str = ".md") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "w") as fh:
        fh.write(content)
    return path


def _fresh_service():
    """A service with isolated chroma + manifest storage for each test."""
    tmpdir = tempfile.mkdtemp()
    embedding = build_embedding_provider()
    store = ChromaVectorStore(
        persist_dir=os.path.join(tmpdir, "chroma"),
        dimensionality=embedding.dimensionality,
    )
    service = IngestionService(
        embedding=embedding,
        vector_store=store,
        manifest_path=os.path.join(tmpdir, "manifest.json"),
    )
    return service


def test_idempotent_reingest_no_duplicates():
    service = _fresh_service()
    store = service.vector_store

    path = _make_tmp_doc("# Hello\n\nThis is a test document about testing.")
    try:
        r1 = service.ingest_file(path, "test.md")
        r2 = service.ingest_file(path, "test.md")  # unchanged
        assert r1.action == "created"
        assert r2.action == "unchanged"
        assert r2.chunk_count == r1.chunk_count
        # Vector count should not grow on re-ingest.
        count_after_first = store.stats().count
        service.ingest_file(path, "test.md")
        assert store.stats().count == count_after_first
    finally:
        os.remove(path)


def test_update_replaces_chunks():
    service = _fresh_service()
    store = service.vector_store

    path = _make_tmp_doc("# v1\n\nOriginal content.")
    try:
        r1 = service.ingest_file(path, "v.md")
        assert r1.action == "created"

        with open(path, "w") as fh:
            fh.write("# v2\n\nUpdated content with different text here.")
        r2 = service.ingest_file(path, "v.md")
        assert r2.action == "updated"
        # Same document id: chunks replaced (chunk count reflects new content).
        ids = store.get_chunk_ids_for_document(r1.document_id)
        assert len(ids) == r2.chunk_count
        assert r2.chunk_count >= 1
    finally:
        os.remove(path)


def test_delete_document():
    service = _fresh_service()
    store = service.vector_store

    path = _make_tmp_doc("# delete me\n\ncontent to be removed.")
    try:
        r = service.ingest_file(path, "delete.md")
        assert store.document_exists(r.document_id)
        deleted = service.delete_document(r.document_id)
        assert deleted > 0
        assert not store.document_exists(r.document_id)
        # Deleting again returns 0.
        assert service.delete_document(r.document_id) == 0
    finally:
        if os.path.exists(path):
            os.remove(path)
