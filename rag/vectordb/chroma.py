"""ChromaDB vector store implementation with persistent local storage."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import chromadb

from rag.config import settings
from rag.vectordb.base import ChunkRecord, CollectionStats, VectorStore

COSINE_SPACE_METADATA = {"hnsw:space": "cosine"}


def _similarity_from_distance(distance: float) -> float:
    """Convert Chroma cosine distance to a 0..1 similarity score."""
    return max(0.0, min(1.0, 1.0 - float(distance)))


class ChromaVectorStore(VectorStore):
    """ChromaDB-backed vector store.

    Uses cosine space so distances are directly convertible to similarity
    scores in [0, 1].  Chunk ids are deterministic, making upserts idempotent.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        dimensionality: Optional[int] = None,
    ) -> None:
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.collection_name
        self.dimensionality = dimensionality
        self._client_obj = None
        self._collection_obj = None

    def _get_client(self):  # noqa: D401 - lazy client
        if self._client_obj is None:
            os.makedirs(self.persist_dir, exist_ok=True)
            self._client_obj = chromadb.PersistentClient(path=self.persist_dir)
        return self._client_obj

    def _get_collection(self):
        if self._collection_obj is None:
            client = self._get_client()
            self._collection_obj = client.get_or_create_collection(
                name=self.collection_name,
                metadata=COSINE_SPACE_METADATA,
            )
        return self._collection_obj

    def initialize(self) -> None:
        self._get_collection()
        # Touch the collection to ensure it exists.

    def upsert_chunks(
        self,
        chunks: List[dict],
        embeddings: List[List[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        collection = self._get_collection()
        ids = [c["chunk_id"] for c in chunks]
        metadatas = []
        documents = []
        for c in chunks:
            metadata = dict(c.get("metadata", {}))
            metadata["document_id"] = c["document_id"]
            metadata["document_name"] = c["document_name"]
            metadata["chunk_index"] = c["chunk_index"]
            metadata["char_count"] = c.get("char_count", len(c["content"]))
            if c.get("page") is not None:
                metadata["page"] = c["page"]
            metadatas.append(metadata)
            documents.append(c["content"])
        collection.upsert(
            ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents
        )

    def delete_document(self, document_id: str) -> int:
        existing = self.get_chunk_ids_for_document(document_id)
        if not existing:
            return 0
        self._get_collection().delete(where={"document_id": document_id})
        return len(existing)

    def search(
        self,
        query_embedding: List[float],
        *,
        top_k: int,
        filters: Optional[dict] = None,
        threshold: float = 0.0,
    ) -> List[ChunkRecord]:
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        top_k = max(1, min(top_k, collection.count()))
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filters or None,
        )
        ids = result.get("ids", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        documents = result.get("documents", [[]])[0] or []

        records: List[ChunkRecord] = []
        for chunk_id, distance, metadata, content in zip(
            ids, distances, metadatas, documents
        ):
            score = _similarity_from_distance(distance)
            if score < threshold:
                continue
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=metadata.get("document_id", ""),
                    document_name=metadata.get("document_name", ""),
                    chunk_index=int(metadata.get("chunk_index", -1)),
                    content=content or "",
                    page=metadata.get("page"),
                    score=round(score, 4),
                    metadata=metadata or {},
                )
            )
        return records

    def get_chunk_ids_for_document(self, document_id: str) -> List[str]:
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        result = collection.get(where={"document_id": document_id})
        return list(result.get("ids", []) or [])

    def stats(self) -> CollectionStats:
        collection = self._get_collection()
        count = collection.count()
        return CollectionStats(
            name=self.collection_name,
            count=count,
            dimensionality=self.dimensionality,
            metadata={
                "persist_dir": self.persist_dir,
                "space": "cosine",
            },
        )

    def document_exists(self, document_id: str) -> bool:
        return len(self.get_chunk_ids_for_document(document_id)) > 0


__all__ = ["ChromaVectorStore", "_similarity_from_distance"]
