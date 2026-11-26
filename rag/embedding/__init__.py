"""Embedding providers (pluggable)."""

from rag.embedding.base import EmbeddingInfo, EmbeddingProvider
from rag.embedding.sentence_transformers import (
    SentenceTransformerEmbedding,
    build_embedding_provider,
)

__all__ = [
    "EmbeddingInfo",
    "EmbeddingProvider",
    "SentenceTransformerEmbedding",
    "build_embedding_provider",
]
