"""Document ingestion: loading, chunking, and the ingestion service."""

from rag.ingestion.chunker import Chunk, chunk_text
from rag.ingestion.loader import (
    DocumentInput,
    DocumentError,
    EmptyDocumentError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
    load_document,
    validate_file_type,
    SUPPORTED_EXTENSIONS,
)
from rag.ingestion.service import (
    IngestionResult,
    IngestionService,
    DocumentManifestEntry,
)

__all__ = [
    "Chunk",
    "chunk_text",
    "DocumentInput",
    "DocumentError",
    "EmptyDocumentError",
    "MalformedDocumentError",
    "UnsupportedFileTypeError",
    "load_document",
    "validate_file_type",
    "SUPPORTED_EXTENSIONS",
    "IngestionResult",
    "IngestionService",
    "DocumentManifestEntry",
]
