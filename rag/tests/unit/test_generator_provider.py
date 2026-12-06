"""Provider failure tests for RAG generation.

Tests that the openai_compatible provider fails clearly and never silently
falls back to mock when credentials are unavailable or the API returns errors.
"""

from __future__ import annotations

from typing import Optional

import httpx
import pytest

from rag.generation.generator import (
    GenerationError,
    GenerationResult,
    GroundedGenerator,
)
from rag.retrieval.retriever import ChunkRecord


def _make_chunk(text: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id="chunk_1",
        document_id="doc_1",
        document_name="test.md",
        chunk_index=0,
        content=text,
        page=1,
        score=0.9,
        metadata={},
    )


def _make_transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


class _FakeSettings:
    """Simple object that mimics rag.config.settings for testing."""

    def __init__(self, **overrides):
        self.llm_provider = "openai_compatible"
        self.llm_base_url = "http://localhost:8000/v1"
        self.llm_api_key = "sk-test123"
        self.llm_model = "gpt-3.5-turbo"
        self.llm_temperature = 0.0
        self.llm_max_tokens = 512
        self.llm_timeout = 60.0
        self.llm_max_retries = 0
        for key, value in overrides.items():
            setattr(self, key, value)


def _patch_settings(**kwargs):
    """Temporarily replace rag.generation.generator.settings with a fake object."""
    import rag.generation.generator as gen_module

    original = gen_module.settings
    gen_module.settings = _FakeSettings(**kwargs)
    return original


def _restore_settings(original):
    """Restore rag.generation.generator.settings to original object."""
    import rag.generation.generator as gen_module

    gen_module.settings = original


def test_missing_base_url_raises():
    """openai_compatible provider with no base_url raises ValueError."""
    original = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url=None,
        llm_api_key="sk-test123",
    )
    try:
        gen = GroundedGenerator()
        gen.provider = "openai_compatible"
        gen.model = "gpt-3.5-turbo"

        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected ValueError for missing base_url")
        except ValueError as exc:
            assert "RAG_LLM_BASE_URL" in str(exc)
    finally:
        _restore_settings(original)


def test_http_401_raises_generation_error():
    """HTTP 401 (invalid API key) raises GenerationError, never mock fallback."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="sk-invalid",
        llm_max_retries=0,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for HTTP 401")
        except GenerationError as exc:
            assert "401" in str(exc)
            assert "sk-invalid" not in str(exc)  # no credentials leaked
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_http_500_raises_generation_error():
    """HTTP 500 (server error) raises GenerationError after retries."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        return httpx.Response(500, json={"error": {"message": "Internal server error"}})

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="sk-test123",
        llm_max_retries=1,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for HTTP 500")
        except GenerationError as exc:
            assert "500" in str(exc)
            assert call_count[0] == 2  # initial + 1 retry
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_http_429_raises_generation_error():
    """HTTP 429 (rate limit) raises GenerationError after retries."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="sk-test123",
        llm_max_retries=1,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for HTTP 429")
        except GenerationError as exc:
            assert "429" in str(exc)
            assert call_count[0] == 2
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_connection_failure_raises_generation_error():
    """Connection failure raises GenerationError after retries."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        raise httpx.ConnectError("Connection refused")

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:9999/v1",
        llm_api_key="sk-test123",
        llm_max_retries=1,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for connection failure")
        except GenerationError as exc:
            assert "connection refused" in str(exc)
            assert call_count[0] == 2
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_timeout_raises_generation_error():
    """Request timeout raises GenerationError after retries."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("Read timeout")

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="sk-test123",
        llm_max_retries=1,
        llm_timeout=0.001,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for timeout")
        except GenerationError as exc:
            assert "request timeout" in str(exc)
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_malformed_response_raises_generation_error():
    """Malformed JSON response raises GenerationError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json at all")

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="sk-test123",
        llm_max_retries=0,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for malformed response")
        except GenerationError as exc:
            msg = str(exc)
            assert "unknown error" in msg or "JSON" in msg
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_retry_exhaustion_raises_generation_error():
    """All retries exhausted raises GenerationError with attempt count."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        raise httpx.ConnectError("Connection refused")

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:9999/v1",
        llm_api_key="sk-test123",
        llm_max_retries=2,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError for retry exhaustion")
        except GenerationError as exc:
            msg = str(exc)
            assert "3 attempt" in msg  # initial + 2 retries
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_explicit_mock_mode_works():
    """Explicit mock mode works without any credentials."""
    gen = GroundedGenerator()
    gen.provider = "mock"
    gen.model = "mock-judge"

    # The mock is extractive: it quotes sentences from the retrieved chunks and
    # abstains when no sentence shares a content word with the question, so the
    # fixture needs a full sentence that overlaps the question lexically.
    chunk = _make_chunk("The standard refund window is 30 days from purchase.")
    result = gen.generate("What is the refund window?", [chunk])

    assert result.provider == "mock"
    assert result.error is None
    assert result.api_call_count == 0
    assert "30 days" in result.answer
    assert result.citations and result.citations[0]["chunk_id"] == chunk.chunk_id


def test_no_credentials_in_error_message():
    """Error messages never contain API keys."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Invalid key sk-1234567890"}}
        )

    transport = _make_transport(handler)

    original_settings = _patch_settings(
        llm_provider="openai_compatible",
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="sk-1234567890",
        llm_max_retries=0,
    )
    gen = GroundedGenerator()
    gen.provider = "openai_compatible"
    gen.model = "gpt-3.5-turbo"

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            gen._generate_openai_compatible("test question", [_make_chunk("hello")])
            raise AssertionError("expected GenerationError")
        except GenerationError as exc:
            msg = str(exc)
            assert "sk-1234567890" not in msg  # credentials never leaked
    finally:
        httpx.Client.__init__ = original_init
        _restore_settings(original_settings)


def test_generation_result_has_provider_fields():
    """GenerationResult includes provider identity fields."""
    result = GenerationResult(
        answer="test answer",
        citations=[],
        model="gpt-3.5-turbo",
        provider="openai_compatible",
        api_call_count=3,
        error=None,
    )
    assert result.provider == "openai_compatible"
    assert result.api_call_count == 3
    assert result.model == "gpt-3.5-turbo"
    assert result.error is None
