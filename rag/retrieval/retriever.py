"""Retrieval layer: embeds a query and fetches the most similar chunks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

from rag.embedding.base import EmbeddingProvider
from rag.config import settings
from rag.vectordb.base import ChunkRecord, VectorStore


@dataclass
class RetrievalResult:
    query: str
    chunks: List[ChunkRecord]
    top_k: int
    threshold: float
    filters: Optional[dict]
    latency_ms: float
    embedding_model: str


class Retriever:
    def __init__(
        self,
        embedding: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self.embedding = embedding
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        filters: Optional[dict] = None,
        threshold: Optional[float] = None,
    ) -> RetrievalResult:
        requested = top_k if top_k is not None else settings.top_k
        # Upper-bound by the configured maximum; the store clamps further to the
        # number of vectors actually held.
        top_k = max(1, min(requested, settings.top_k))
        threshold = settings.relevance_threshold if threshold is None else threshold

        start = time.perf_counter()
        query_embedding = self.embedding.embed_query(query)
        chunks = self.vector_store.search(
            query_embedding,
            top_k=top_k,
            filters=filters,
            threshold=threshold,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        return RetrievalResult(
            query=query,
            chunks=chunks,
            top_k=top_k,
            threshold=threshold,
            filters=filters,
            latency_ms=round(latency_ms, 3),
            embedding_model=self.embedding.info().model_name,
        )


__all__ = ["Retriever", "RetrievalResult"]
