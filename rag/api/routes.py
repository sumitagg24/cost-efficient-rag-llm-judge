"""FastAPI routes for the RAG application."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from rag.api.models import (
    Citation,
    DocumentDeleteResponse,
    DocumentListItem,
    DocumentUploadResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    StatsResponse,
)
from rag.config import settings
from rag.embedding import build_embedding_provider
from rag.generation.generator import GroundedGenerator
from rag.ingestion.loader import (
    DocumentError,
    EmptyDocumentError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
    load_document,
    validate_file_type,
)
from rag.ingestion.service import IngestionService
from rag.observability.logger import QueryEvent, QueryLogger, new_query_id, now_iso
from rag.retrieval.retriever import Retriever
from rag.vectordb.chroma import ChromaVectorStore

router = APIRouter()

# --------------------------------------------------------------------------- #
# Singletons (initialized on first request)
# --------------------------------------------------------------------------- #
_embedding = None
_vector_store = None
_ingestion_service = None
_retriever = None
_generator = None
_logger = QueryLogger()


def _get_embedding():
    global _embedding
    if _embedding is None:
        _embedding = build_embedding_provider()
    return _embedding


def _get_vector_store():
    global _vector_store
    if _vector_store is None:
        from rag.config import settings as _s

        _vector_store = ChromaVectorStore(
            dimensionality=_s.embedding_dim,
        )
    return _vector_store


def _get_ingestion_service():
    global _ingestion_service
    if _ingestion_service is None:
        _ingestion_service = IngestionService(
            embedding=_get_embedding(),
            vector_store=_get_vector_store(),
        )
    return _ingestion_service


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever(
            embedding=_get_embedding(),
            vector_store=_get_vector_store(),
        )
    return _retriever


def _get_generator():
    global _generator
    if _generator is None:
        _generator = GroundedGenerator()
    return _generator


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["system"],
)
def health() -> HealthResponse:
    embedding = _get_embedding()
    store = _get_vector_store()
    stats = store.stats()
    return HealthResponse(
        status="ok",
        embedding={
            "provider": embedding.info().provider,
            "model": embedding.info().model_name,
            "dimensionality": embedding.info().dimensionality,
        },
        collection={
            "name": stats.name,
            "count": stats.count,
        },
    )


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    tags=["documents"],
    responses={400: {"model": ErrorResponse}, 415: {"model": ErrorResponse}},
)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Upload a file and ingest it into the vector store."""
    filename = file.filename or "uploaded_document"
    try:
        validate_file_type(filename)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc

    os_upload_dir = settings.upload_dir
    os.makedirs(os_upload_dir, exist_ok=True)
    suffix = os.path.splitext(filename)[1].lower()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix, dir=os_upload_dir
        ) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        document_name = filename
        result = _get_ingestion_service().ingest_file(tmp_path, document_name)
        return DocumentUploadResponse(
            document_id=result.document_id,
            document_name=result.document_name,
            action=result.action,
            chunk_count=result.chunk_count,
        )
    except EmptyDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MalformedDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        try:
            await file.close()
        except Exception:  # noqa: BLE001
            pass


@router.post(
    "/documents/ingest",
    response_model=DocumentUploadResponse,
    tags=["documents"],
)
def ingest_document_path(body: Dict[str, str]) -> DocumentUploadResponse:
    """Ingest a document already present on disk. Body: {"path": "...", "document_name": "..."}."""
    path = body.get("path")
    if not path:
        raise HTTPException(status_code=400, detail="Missing 'path' in request body")
    document_name = body.get("document_name")
    try:
        result = _get_ingestion_service().ingest_file(path, document_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except MalformedDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DocumentUploadResponse(
        document_id=result.document_id,
        document_name=result.document_name,
        action=result.action,
        chunk_count=result.chunk_count,
    )


@router.get(
    "/documents",
    response_model=List[DocumentListItem],
    tags=["documents"],
)
def list_documents() -> List[DocumentListItem]:
    docs = _get_ingestion_service().list_documents()
    return [
        DocumentListItem(
            document_id=d.document_id,
            document_name=d.document_name,
            content_hash=d.content_hash,
            chunk_count=d.chunk_count,
            path=d.path,
        )
        for d in docs
    ]


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    tags=["documents"],
)
def delete_document(document_id: str) -> DocumentDeleteResponse:
    deleted = _get_ingestion_service().delete_document(document_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentDeleteResponse(document_id=document_id, deleted_chunks=deleted)


@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
)
def query(request: QueryRequest) -> QueryResponse:
    total_start = time.perf_counter()

    retrieval = _get_retriever().retrieve(
        request.question,
        top_k=request.top_k,
        filters=request.filters,
        threshold=request.threshold,
    )

    gen_result = _get_generator().generate(request.question, retrieval.chunks)

    total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 3)

    citations = [
        Citation(
            citation_index=c["citation_index"],
            chunk_id=c["chunk_id"],
            document_id=c["document_id"],
            document_name=c["document_name"],
            chunk_index=c["chunk_index"],
            page=c["page"],
            score=c["score"],
        )
        for c in gen_result.citations
    ]
    retrieved = [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            document_name=c.document_name,
            chunk_index=c.chunk_index,
            content=c.content,
            page=c.page,
            score=c.score,
        )
        for c in retrieval.chunks
    ]

    response = QueryResponse(
        answer=gen_result.answer,
        citations=citations,
        retrieved_chunks=retrieved,
        retrieval_latency_ms=retrieval.latency_ms,
        generation_latency_ms=gen_result.latency_ms,
        total_latency_ms=total_latency_ms,
        prompt_tokens=gen_result.prompt_tokens,
        completion_tokens=gen_result.completion_tokens,
        total_tokens=gen_result.total_tokens,
        model=gen_result.model,
        embedding_model=retrieval.embedding_model,
        top_k=retrieval.top_k,
        threshold=retrieval.threshold,
    )

    # Observability: log the query (no document contents or API keys).
    try:
        _logger.log(
            QueryEvent(
                timestamp=now_iso(),
                query_id=new_query_id(),
                question=request.question,
                top_k=retrieval.top_k,
                relevance_threshold=retrieval.threshold,
                retrieval_latency_ms=retrieval.latency_ms,
                generation_latency_ms=gen_result.latency_ms,
                total_latency_ms=total_latency_ms,
                retrieved_chunk_count=len(retrieved),
                prompt_tokens=gen_result.prompt_tokens,
                completion_tokens=gen_result.completion_tokens,
                total_tokens=gen_result.total_tokens,
                model=gen_result.model or retrieval.embedding_model,
                filters=request.filters,
            )
        )
    except Exception:  # noqa: BLE001
        # Observability must never break a query.
        pass

    return response


@router.get(
    "/stats",
    response_model=StatsResponse,
    tags=["system"],
)
def stats() -> StatsResponse:
    store = _get_vector_store()
    store_stats = store.stats()
    docs = _get_ingestion_service().list_documents()
    return StatsResponse(
        collection_name=store_stats.name,
        vector_count=store_stats.count,
        dimensionality=store_stats.dimensionality,
        document_count=len(docs),
        documents=[
            DocumentListItem(
                document_id=d.document_id,
                document_name=d.document_name,
                content_hash=d.content_hash,
                chunk_count=d.chunk_count,
                path=d.path,
            )
            for d in docs
        ],
    )


__all__ = ["router"]
