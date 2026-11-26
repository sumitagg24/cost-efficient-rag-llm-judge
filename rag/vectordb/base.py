"""Vector store abstraction so another database can be swapped in later."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ChunkRecord:
    """A stored chunk returned by the vector store."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    content: str
    page: Optional[int]
    score: float
    metadata: dict


@dataclass
class CollectionStats:
    name: str
    count: int
    dimensionality: Optional[int]
    metadata: dict


class VectorStore(ABC):
    """Abstract vector store interface."""

    @abstractmethod
    def initialize(self) -> None:
        """Create/recreate the collection if needed."""

    @abstractmethod
    def upsert_chunks(
        self,
        chunks: List[dict],
        embeddings: List[List[float]],
    ) -> None:
        """Insert or update chunks with their embeddings."""

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Delete all chunks for a document; returns number deleted."""

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        *,
        top_k: int,
        filters: Optional[dict] = None,
        threshold: float = 0.0,
    ) -> List[ChunkRecord]:
        """Return top-k similar chunks above ``threshold`` similarity."""

    @abstractmethod
    def get_chunk_ids_for_document(self, document_id: str) -> List[str]:
        """List stored chunk ids for a document."""

    @abstractmethod
    def stats(self) -> CollectionStats:
        """Return collection statistics."""

    @abstractmethod
    def document_exists(self, document_id: str) -> bool:
        """Whether any chunk exists for the document."""


__all__ = ["ChunkRecord", "CollectionStats", "VectorStore"]
