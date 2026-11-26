"""Sentence Transformers embedding provider (default, fully local)."""

from __future__ import annotations

from typing import List, Optional

from rag.embedding.base import EmbeddingInfo, EmbeddingProvider
from rag.config import settings


class SentenceTransformerEmbedding(EmbeddingProvider):
    """Local Sentence Transformers embeddings.

    Uses ``sentence-transformers/all-MiniLM-L6-v2`` by default (384-dimensional
    vectors, runs entirely on CPU, no API key required).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        normalize: bool = True,
        device: Optional[str] = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency error
            raise ImportError(
                "sentence-transformers is required for this provider. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        self.model_name = model_name or settings.embedding_model
        self.normalize = normalize
        self.device = device
        self._model = SentenceTransformer(self.model_name, device=device)
        self._dimensionality = self._get_dimensionality()

    def _get_dimensionality(self) -> int:
        try:
            dim = self._model.get_sentence_embedding_dimension()
            if dim is None:
                raise ValueError("dimension not reported by model")
            return int(dim)
        except Exception:  # pragma: no cover - defensive
            # Fall back to a single encode call to discover dimensionality.
            sample = self.embed_texts(["dimensionality probe"])
            return len(sample[0])

    def _normalize(self, vectors: List[List[float]]) -> List[List[float]]:
        if not self.normalize:
            return vectors
        normalized: List[List[float]] = []
        for vec in vectors:
            norm = sum(x * x for x in vec) ** 0.5
            if norm == 0:
                normalized.append(vec)
            else:
                normalized.append([x / norm for x in vec])
        return normalized

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def info(self) -> EmbeddingInfo:
        try:
            version = getattr(self._model, "model_card_data", None)
            model_version = None
            if version is not None:
                model_version = getattr(version, "base_model", None) or str(version)
        except Exception:  # pragma: no cover - defensive
            model_version = None
        return EmbeddingInfo(
            provider="sentence_transformers",
            model_name=self.model_name,
            model_version=model_version,
            dimensionality=self._dimensionality,
            config={
                "normalize": self.normalize,
                "device": self.device,
                "framework": "sentence-transformers",
            },
        )

    @property
    def dimensionality(self) -> int:
        return self._dimensionality


def build_embedding_provider() -> EmbeddingProvider:
    """Build the configured embedding provider."""
    provider = settings.embedding_provider
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedding(
            normalize=settings.embedding_normalize,
        )
    raise ValueError(f"Unknown embedding provider: {provider}")


__all__ = ["SentenceTransformerEmbedding", "build_embedding_provider"]
