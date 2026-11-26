"""Pluggable embedding provider abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class EmbeddingInfo:
    """Describes an embedding model and its configuration."""

    provider: str
    model_name: str
    model_version: Optional[str]
    dimensionality: int
    config: dict


class EmbeddingProvider(ABC):
    """Abstract embedding provider.

    Implementations must be deterministic for a given input so that idempotent
    ingestion produces identical vectors.
    """

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts, returning one vector per text."""

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""

    @abstractmethod
    def info(self) -> EmbeddingInfo:
        """Return model metadata and configuration."""

    @property
    @abstractmethod
    def dimensionality(self) -> int:
        """Embedding vector dimensionality."""


__all__ = ["EmbeddingProvider", "EmbeddingInfo"]
