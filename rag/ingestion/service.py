"""Document ingestion service.

Coordinates loading, chunking, embedding and vector storage.  Ingestion is
idempotent: re-ingesting an unchanged document creates no new vectors, while an
updated document replaces its chunks.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from typing import List, Optional

from rag.embedding.base import EmbeddingProvider
from rag.ingestion.chunker import CHUNKER_VERSION, chunk_text
from rag.ingestion.loader import (
    DocumentInput,
    load_document,
)
from rag.vectordb.base import VectorStore


@dataclass
class IngestionResult:
    document_id: str
    document_name: str
    action: str  # "created" | "updated" | "unchanged" | "deleted"
    chunk_count: int
    chunks: List[dict]


@dataclass
class DocumentManifestEntry:
    document_id: str
    document_name: str
    content_hash: str
    chunk_count: int
    path: Optional[str] = None
    chunker_version: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


class IngestionService:
    def __init__(
        self,
        embedding: EmbeddingProvider,
        vector_store: VectorStore,
        manifest_path: str = "rag/data/manifest.json",
    ) -> None:
        self.embedding = embedding
        self.vector_store = vector_store
        self.manifest_path = manifest_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.manifest_path), exist_ok=True)
        self.vector_store.initialize()

    # ------------------------------------------------------------------ #
    # Manifest
    # ------------------------------------------------------------------ #
    def _load_manifest(self) -> dict:
        if not os.path.exists(self.manifest_path):
            return {}
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_manifest(self, manifest: dict) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)

    def list_documents(self) -> List[DocumentManifestEntry]:
        manifest = self._load_manifest()
        return [DocumentManifestEntry(**v) for v in manifest.values()]

    def get_document(self, document_id: str) -> Optional[DocumentManifestEntry]:
        manifest = self._load_manifest()
        entry = manifest.get(document_id)
        return DocumentManifestEntry(**entry) if entry else None

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingest_file(
        self, path: str, document_name: Optional[str] = None
    ) -> IngestionResult:
        with self._lock:
            return self._ingest_file_locked(path, document_name)

    def _ingest_file_locked(
        self, path: str, document_name: Optional[str] = None
    ) -> IngestionResult:
        document = load_document(path, document_name)
        return self.ingest_document(document)

    def ingest_document(self, document: DocumentInput) -> IngestionResult:
        manifest = self._load_manifest()
        existing = manifest.get(document.document_id)

        chunk_size = self._chunk_size()
        chunk_overlap = self._chunk_overlap()
        same_chunking = (
            existing is not None
            and existing.get("chunker_version") == CHUNKER_VERSION
            and existing.get("chunk_size") == chunk_size
            and existing.get("chunk_overlap") == chunk_overlap
        )

        if (
            same_chunking
            and existing.get("content_hash") == document.content_hash
        ):
            # Unchanged: idempotent, no new vectors.
            return IngestionResult(
                document_id=document.document_id,
                document_name=document.document_name,
                action="unchanged",
                chunk_count=int(existing.get("chunk_count", 0)),
                chunks=[],
            )

        # Updated or new document: remove old chunks first.
        if existing:
            self.vector_store.delete_document(document.document_id)

        chunks = chunk_text(
            document.content,
            document.document_id,
            document.document_name,
            chunk_size=self._chunk_size(),
            chunk_overlap=self._chunk_overlap(),
            pages=document.pages,
            base_metadata=document.metadata,
        )

        if not chunks:
            # Empty document after chunking: record but store nothing.
            manifest[document.document_id] = asdict(
                DocumentManifestEntry(
                    document_id=document.document_id,
                    document_name=document.document_name,
                    content_hash=document.content_hash,
                    chunk_count=0,
                    chunker_version=CHUNKER_VERSION,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            self._save_manifest(manifest)
            return IngestionResult(
                document_id=document.document_id,
                document_name=document.document_name,
                action="created",
                chunk_count=0,
                chunks=[],
            )

        embeddings = self.embedding.embed_texts([c.content for c in chunks])

        chunk_dicts = [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "document_name": c.document_name,
                "chunk_index": c.chunk_index,
                "content": c.content,
                "page": c.page,
                "char_count": c.char_count,
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        self.vector_store.upsert_chunks(chunk_dicts, embeddings)

        manifest[document.document_id] = asdict(
            DocumentManifestEntry(
                document_id=document.document_id,
                document_name=document.document_name,
                content_hash=document.content_hash,
                chunk_count=len(chunks),
                chunker_version=CHUNKER_VERSION,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
        self._save_manifest(manifest)

        return IngestionResult(
            document_id=document.document_id,
            document_name=document.document_name,
            action="updated" if existing else "created",
            chunk_count=len(chunks),
            chunks=chunk_dicts,
        )

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            manifest = self._load_manifest()
            if document_id not in manifest:
                return 0
            deleted = self.vector_store.delete_document(document_id)
            del manifest[document_id]
            self._save_manifest(manifest)
            return deleted

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _chunk_size(self) -> int:
        from rag.config import settings

        return settings.chunk_size

    def _chunk_overlap(self) -> int:
        from rag.config import settings

        return settings.chunk_overlap


__all__ = ["IngestionService", "IngestionResult", "DocumentManifestEntry"]
