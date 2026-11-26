"""Document loading for PDF, HTML and Markdown files.

Each loader returns a :class:`DocumentInput` carrying extracted text, per-page
text (where available) and source metadata.  Malformed and empty documents are
handled gracefully by raising :class:`DocumentError` subclasses that the API
layer turns into structured HTTP errors.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
from dataclasses import dataclass, field
from typing import List, Optional

from bs4 import BeautifulSoup


class DocumentError(Exception):
    """Base class for document loading errors."""


class EmptyDocumentError(DocumentError):
    """The document contained no extractable text."""


class MalformedDocumentError(DocumentError):
    """The document could not be parsed."""


class UnsupportedFileTypeError(DocumentError):
    """The file type is not supported for ingestion."""


SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".markdown"}


@dataclass
class DocumentInput:
    """A document ready for chunking and embedding."""

    document_id: str
    document_name: str
    content: str
    pages: List[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()


def _document_id(document_name: str) -> str:
    """Deterministic, stable document identifier from the document name.

    The identifier is stable across re-ingestions of the same document so that
    updates replace the existing chunks (idempotency is detected separately via
    the content hash stored in the manifest).
    """
    safe_name = "".join(c if c.isalnum() else "_" for c in document_name)
    return f"doc_{safe_name}"


def validate_file_type(filename: str) -> str:
    """Return the normalized extension for a filename, raising if unsupported."""
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return ext


def load_pdf(path: str, document_name: str) -> DocumentInput:
    """Extract text from a PDF, preserving per-page text and page numbers."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - dependency error
        raise MalformedDocumentError("PyMuPDF is not installed") from exc

    try:
        doc = fitz.open(path)
    except Exception as exc:  # noqa: BLE001 - malformed PDF
        raise MalformedDocumentError(f"Cannot open PDF: {exc}") from exc

    pages: List[dict] = []
    parts: List[str] = []
    try:
        for page_number in range(len(doc)):
            page = doc[page_number]
            text = page.get_text("text") or ""
            pages.append(
                {
                    "page": page_number + 1,
                    "text": text,
                    "char_count": len(text),
                }
            )
            if text.strip():
                parts.append(f"\n--- Page {page_number + 1} ---\n{text}")
    finally:
        doc.close()

    content = "\n".join(parts).strip()
    if not content:
        raise EmptyDocumentError(f"PDF '{document_name}' contains no extractable text.")

    return DocumentInput(
        document_id=_document_id(document_name),
        document_name=document_name,
        content=content,
        pages=pages,
        metadata={
            "source": document_name,
            "type": "pdf",
            "page_count": len(pages),
        },
    )


def load_html(path: str, document_name: str) -> DocumentInput:
    """Extract readable text from an HTML file using BeautifulSoup."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except OSError as exc:
        raise MalformedDocumentError(f"Cannot read HTML file: {exc}") from exc

    if not raw.strip():
        raise EmptyDocumentError(f"HTML '{document_name}' is empty.")

    try:
        soup = BeautifulSoup(raw, "html.parser")
        # Remove script/style content before extracting text.
        for tag in soup(["script", "style", "noscript", "head"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    except Exception as exc:  # noqa: BLE001
        raise MalformedDocumentError(f"Cannot parse HTML: {exc}") from exc

    lines = [line.strip() for line in text.splitlines()]
    content = "\n".join(line for line in lines if line.strip()).strip()
    if not content:
        raise EmptyDocumentError(f"HTML '{document_name}' contains no readable text.")

    title = (
        soup.title.string.strip() if soup.title and soup.title.string else document_name
    )
    return DocumentInput(
        document_id=_document_id(document_name),
        document_name=document_name,
        content=content,
        pages=[{"page": 1, "text": content, "char_count": len(content)}],
        metadata={
            "source": document_name,
            "type": "html",
            "title": title,
        },
    )


def load_markdown(path: str, document_name: str) -> DocumentInput:
    """Load a Markdown file as readable text."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except OSError as exc:
        raise MalformedDocumentError(f"Cannot read Markdown file: {exc}") from exc

    if not raw.strip():
        raise EmptyDocumentError(f"Markdown '{document_name}' is empty.")

    # Light normalization: strip fenced code block markers but keep code text,
    # collapse leading/trailing whitespace.  We intentionally keep the markdown
    # body readable rather than rendering it.
    content = raw.strip()
    content = content.replace("```", "").replace("~~~", "")
    content = "\n".join(line.rstrip() for line in content.splitlines()).strip()
    if not content:
        raise EmptyDocumentError(
            f"Markdown '{document_name}' contains no readable text."
        )

    return DocumentInput(
        document_id=_document_id(document_name),
        document_name=document_name,
        content=content,
        pages=[{"page": 1, "text": content, "char_count": len(content)}],
        metadata={
            "source": document_name,
            "type": "markdown",
        },
    )


def load_document(path: str, document_name: Optional[str] = None) -> DocumentInput:
    """Dispatch to the correct loader based on file extension."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Document not found: {path}")
    name = document_name or os.path.basename(path)
    ext = validate_file_type(name)

    if ext == ".pdf":
        return load_pdf(path, name)
    if ext in (".html", ".htm"):
        return load_html(path, name)
    if ext in (".md", ".markdown"):
        return load_markdown(path, name)

    # validate_file_type already guarantees we never reach here.
    raise UnsupportedFileTypeError(f"Unsupported file type: {ext}")


__all__ = [
    "DocumentInput",
    "DocumentError",
    "EmptyDocumentError",
    "MalformedDocumentError",
    "UnsupportedFileTypeError",
    "load_document",
    "validate_file_type",
    "SUPPORTED_EXTENSIONS",
]
