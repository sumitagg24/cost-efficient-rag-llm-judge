"""Pydantic request/response schemas for the RAG API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str
    document_name: str
    action: str
    chunk_count: int


class DocumentListItem(BaseModel):
    document_id: str
    document_name: str
    content_hash: str
    chunk_count: int
    path: Optional[str] = None


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted_chunks: int


class Citation(BaseModel):
    citation_index: int
    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    page: Optional[int]
    score: float


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    content: str
    page: Optional[int]
    score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=100)
    filters: Optional[Dict[str, Any]] = Field(default=None)
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieved_chunks: List[RetrievedChunk]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    model: str
    embedding_model: str
    top_k: int
    threshold: float


class StatsResponse(BaseModel):
    collection_name: str
    vector_count: int
    dimensionality: Optional[int]
    document_count: int
    documents: List[DocumentListItem]


class HealthResponse(BaseModel):
    status: str
    embedding: dict
    collection: dict


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


__all__ = [
    "DocumentUploadResponse",
    "DocumentListItem",
    "DocumentDeleteResponse",
    "Citation",
    "RetrievedChunk",
    "QueryRequest",
    "QueryResponse",
    "StatsResponse",
    "HealthResponse",
    "ErrorResponse",
]
