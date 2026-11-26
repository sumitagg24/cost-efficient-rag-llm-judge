"""Latency and ingestion performance benchmarks (actual measured values)."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from rag.config import settings
from rag.embedding import build_embedding_provider
from rag.ingestion.service import IngestionService
from rag.retrieval.retriever import Retriever
from rag.vectordb.chroma import ChromaVectorStore

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

QUERIES = [
    "How many days of paid annual leave do Acme employees receive per year?",
    "What is the expense submission limit without pre-approval?",
    "Which plan includes SSO and advanced analytics?",
    "How soon must a security incident be reported?",
    "Does the Starter plan include 24/7 phone support?",
    "What is the SOC compliance certification of Acme Insights?",
    "Can unused annual leave be carried over to the next year?",
    "Is there a discount for annual billing?",
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    d = k - f
    return ordered[f] * (1 - d) + ordered[c] * d


def run(corpus_dir: str | None = None) -> dict:
    from rag.ingestion.loader import load_document
    from rag.ingestion.chunker import chunk_text

    corpus_dir = corpus_dir or os.path.join(os.path.dirname(__file__), "..", "corpus")

    embedding = build_embedding_provider()
    store = ChromaVectorStore(dimensionality=settings.embedding_dim)
    service = IngestionService(embedding=embedding, vector_store=store)
    retriever = Retriever(embedding=embedding, vector_store=store)

    # --- Ingestion benchmark ---
    files = [
        os.path.join(corpus_dir, f)
        for f in sorted(os.listdir(corpus_dir))
        if os.path.isfile(os.path.join(corpus_dir, f))
    ]
    ingest_start = time.perf_counter()
    total_chunks = 0
    for path in files:
        try:
            result = service.ingest_file(path, os.path.basename(path))
        except Exception as exc:  # noqa: BLE001
            print(f"[bench] skip {path}: {exc}")
            continue
        total_chunks += result.chunk_count
    ingest_elapsed = time.perf_counter() - ingest_start

    # --- Embedding benchmark (standalone) ---
    sample_texts = [
        f"Embedding benchmark text number {i} about Acme Corp policies."
        for i in range(50)
    ]
    t0 = time.perf_counter()
    embedding.embed_texts(sample_texts)
    embed_elapsed = time.perf_counter() - t0
    embed_ms_per_1000 = (embed_elapsed / len(sample_texts)) * 1000.0

    # --- Retrieval benchmark ---
    retrieval_latencies = []
    chunk_counts = []
    for q in QUERIES:
        t0 = time.perf_counter()
        res = retriever.retrieve(q, top_k=settings.top_k)
        retrieval_latencies.append((time.perf_counter() - t0) * 1000.0)
        chunk_counts.append(len(res.chunks))

    results = {
        "embedding_model": embedding.info().model_name,
        "embedding_dimensionality": embedding.info().dimensionality,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "ingestion": {
            "files": len(files),
            "total_chunks": total_chunks,
            "elapsed_seconds": round(ingest_elapsed, 4),
            "chunks_per_second": (
                round(total_chunks / ingest_elapsed, 2) if ingest_elapsed else 0
            ),
        },
        "embedding": {
            "texts": len(sample_texts),
            "elapsed_seconds": round(embed_elapsed, 4),
            "ms_per_1000_texts": round(embed_ms_per_1000, 3),
        },
        "retrieval": {
            "queries": len(QUERIES),
            "latencies_ms": [round(x, 3) for x in retrieval_latencies],
            "p50_ms": round(_percentile(retrieval_latencies, 50), 3),
            "p95_ms": round(_percentile(retrieval_latencies, 95), 3),
            "mean_ms": round(statistics.mean(retrieval_latencies), 3),
            "retrieved_chunk_counts": chunk_counts,
        },
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(
        os.path.join(RESULTS_DIR, "latency_results.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
