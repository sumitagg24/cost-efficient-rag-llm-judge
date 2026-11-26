"""Unit tests for the document loaders."""

from __future__ import annotations

import os
import tempfile

from rag.ingestion.loader import (
    EmptyDocumentError,
    MalformedDocumentError,
    UnsupportedFileTypeError,
    load_document,
    validate_file_type,
)


def _write_tmp(content: str, suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "w") as fh:
        fh.write(content)
    return path


def test_validate_accepted():
    assert validate_file_type("a.pdf") == ".pdf"
    assert validate_file_type("a.html") == ".html"
    assert validate_file_type("a.md") == ".md"
    assert validate_file_type("a.markdown") == ".markdown"


def test_validate_rejected():
    for name in ["a.txt", "a.docx", "a.jpg"]:
        try:
            validate_file_type(name)
            raise AssertionError(f"expected error for {name}")
        except UnsupportedFileTypeError:
            pass


def test_markdown_load():
    path = _write_tmp("# Title\n\nSome content.", ".md")
    doc = load_document(path, "x.md")
    assert "Title" in doc.content
    assert doc.metadata["type"] == "markdown"
    assert doc.document_id


def test_html_load():
    html = "<html><head><title>T</title></head><body><p>Hello world</p><script>bad()</script></body></html>"
    path = _write_tmp(html, ".html")
    doc = load_document(path, "x.html")
    assert "Hello world" in doc.content
    assert "bad()" not in doc.content
    assert doc.metadata["type"] == "html"


def test_empty_document():
    path = _write_tmp("", ".md")
    try:
        load_document(path, "empty.md")
        raise AssertionError("expected EmptyDocumentError")
    except EmptyDocumentError:
        pass


def test_malformed_pdf():
    path = _write_tmp("not a pdf", ".pdf")
    try:
        load_document(path, "bad.pdf")
        raise AssertionError("expected MalformedDocumentError")
    except MalformedDocumentError:
        pass


def test_missing_file():
    try:
        load_document("/nonexistent/file.md")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass
