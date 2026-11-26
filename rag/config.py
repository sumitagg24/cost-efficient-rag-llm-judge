"""RAG application configuration.

All settings are readable from environment variables prefixed with ``RAG_``
(e.g. ``RAG_EMBEDDING_MODEL``) or from a ``.env`` file.  Secrets such as LLM
API keys must never be committed; see ``.env.example``.
"""

from __future__ import annotations

from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ------------------------------------------------------------------ #
    # Embedding
    # ------------------------------------------------------------------ #
    embedding_provider: str = Field(
        default="sentence_transformers",
        description="Embedding provider: sentence_transformers (default).",
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence Transformers model identifier.",
    )
    embedding_dim: int = Field(
        default=384,
        description="Embedding dimensionality for the default model.",
    )
    embedding_normalize: bool = Field(
        default=True,
        description="L2-normalize embeddings before storage/search.",
    )

    # ------------------------------------------------------------------ #
    # Chunking
    # ------------------------------------------------------------------ #
    chunk_size: int = Field(
        default=500,
        description="Maximum characters per chunk.",
        ge=50,
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap characters carried between consecutive chunks.",
        ge=0,
    )

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    top_k: int = Field(
        default=5,
        description="Default number of chunks to retrieve.",
        ge=1,
    )
    relevance_threshold: float = Field(
        default=0.0,
        description="Minimum similarity score (0..1) for a chunk to be returned.",
    )

    # ------------------------------------------------------------------ #
    # Vector storage (ChromaDB)
    # ------------------------------------------------------------------ #
    chroma_persist_dir: str = Field(
        default="rag/data/chroma",
        description="Directory for persistent ChromaDB storage.",
    )
    collection_name: str = Field(
        default="rag_documents",
        description="ChromaDB collection name.",
    )

    # ------------------------------------------------------------------ #
    # LLM generation
    # ------------------------------------------------------------------ #
    llm_provider: str = Field(
        default="mock",
        description="Generation provider: mock | openai_compatible.",
    )
    llm_base_url: Optional[str] = Field(
        default=None,
        description="Base URL for an OpenAI-compatible chat completions API.",
    )
    llm_api_key: Optional[str] = Field(
        default=None,
        description="API key for the LLM provider (never logged).",
    )
    llm_model: str = Field(
        default="gpt-3.5-turbo",
        description="LLM model identifier.",
    )
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=512, ge=1)
    llm_timeout: float = Field(
        default=60.0, ge=1.0, description="LLM request timeout in seconds."
    )
    llm_max_retries: int = Field(
        default=2, ge=0, description="LLM request retry count."
    )

    # ------------------------------------------------------------------ #
    # Application
    # ------------------------------------------------------------------ #
    log_level: str = Field(default="INFO")
    upload_dir: str = Field(default="rag/corpus/uploads")
    query_log_path: str = Field(default="rag/data/query_log.jsonl")

    model_config = {
        "env_file": ".env",
        "env_prefix": "RAG_",
        "case_sensitive": False,
        "extra": "ignore",
    }


settings = Settings()

__all__ = ["settings", "Settings"]
