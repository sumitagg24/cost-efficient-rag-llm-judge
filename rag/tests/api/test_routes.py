"""API tests for the RAG FastAPI application."""

from __future__ import annotations

from fastapi.testclient import TestClient

from rag.app import create_app


client = TestClient(create_app())


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["embedding"]["provider"] == "sentence_transformers"
    assert data["embedding"]["dimensionality"] == 384


def test_upload_unsupported_type():
    resp = client.post(
        "/documents/upload",
        files={"file": ("bad.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 415


def test_upload_markdown_and_stats():
    resp = client.post(
        "/documents/upload",
        files={
            "file": (
                "notes.md",
                b"# Notes\n\nThis is a test note about testing.",
                "text/markdown",
            )
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["chunk_count"] >= 1
    doc_id = data["document_id"]

    # List documents.
    resp = client.get("/documents")
    assert resp.status_code == 200
    docs = resp.json()
    assert any(d["document_id"] == doc_id for d in docs)

    # Stats.
    resp = client.get("/stats")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["vector_count"] >= 1

    # Delete.
    resp = client.delete(f"/documents/{doc_id}")
    assert resp.status_code == 200
    assert resp.json()["deleted_chunks"] >= 1


def test_query_no_context():
    resp = client.post(
        "/query",
        json={
            "question": "What is the meaning of life according to nothing?",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "answer" in data
    assert "citations" in data
    assert "retrieval_latency_ms" in data
    assert "generation_latency_ms" in data
    assert "total_latency_ms" in data
    assert "model" in data


def test_query_invalid_top_k():
    resp = client.post("/query", json={"question": "hello", "top_k": 0})
    assert resp.status_code == 422


def test_query_relevance_threshold_range():
    resp = client.post(
        "/query",
        json={"question": "hello", "threshold": 1.5},
    )
    assert resp.status_code == 422
