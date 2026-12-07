"""Provider failure tests for LLM-as-Judge.

Tests that the openai_compatible judge provider fails clearly and never silently
falls back to mock when credentials are unavailable or the API returns errors.
"""

from __future__ import annotations

from typing import Optional

import httpx
import pytest

from judge.pipeline.judge import JudgeError, LLMJudge


def _make_transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_missing_base_url_raises():
    """openai_compatible judge with no base_url raises JudgeError."""
    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url=None,
        api_key="sk-test123",
    )
    try:
        judge._openai_compatible_call("test prompt")
        raise AssertionError("expected JudgeError for missing base_url")
    except JudgeError as exc:
        assert "base_url" in str(exc)


def test_missing_api_key_allowed():
    """openai_compatible judge with no api_key is allowed (some providers allow anon)."""
    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key=None,
    )
    assert judge.provider == "openai_compatible"
    assert judge.api_key is None


def test_http_401_raises_judge_error():
    """HTTP 401 (invalid API key) raises JudgeError, never silent fallback."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-invalid",
        max_retries=0,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError for HTTP 401")
        except JudgeError as exc:
            assert "401" in str(exc)
            assert "sk-invalid" not in str(exc)  # no credentials leaked
    finally:
        httpx.Client.__init__ = original_init


def test_http_500_raises_judge_error():
    """HTTP 500 raises JudgeError after retries."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        return httpx.Response(500, json={"error": {"message": "Internal error"}})

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-test123",
        max_retries=1,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError for HTTP 500")
        except JudgeError as exc:
            assert "500" in str(exc)
            assert call_count[0] == 2  # initial + 1 retry
    finally:
        httpx.Client.__init__ = original_init


def test_connection_failure_raises_judge_error():
    """Connection failure raises JudgeError after retries."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:9999/v1",
        api_key="sk-test123",
        max_retries=1,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError for connection failure")
        except JudgeError as exc:
            assert "connection refused" in str(exc)
    finally:
        httpx.Client.__init__ = original_init


def test_timeout_raises_judge_error():
    """Request timeout raises JudgeError after retries."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("Read timeout")

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-test123",
        max_retries=1,
        timeout_seconds=0.001,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError for timeout")
        except JudgeError as exc:
            assert "request timeout" in str(exc)
    finally:
        httpx.Client.__init__ = original_init


def test_malformed_response_raises_judge_error():
    """Malformed JSON response raises JudgeError."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json at all")

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-test123",
        max_retries=0,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError for malformed response")
        except JudgeError as exc:
            assert "unknown error" in str(exc) or "JSON" in str(exc)
    finally:
        httpx.Client.__init__ = original_init


def test_retry_exhaustion_raises_judge_error():
    """All retries exhausted raises JudgeError with attempt count."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        raise httpx.ConnectError("Connection refused")

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:9999/v1",
        api_key="sk-test123",
        max_retries=2,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError for retry exhaustion")
        except JudgeError as exc:
            msg = str(exc)
            assert "3 attempt" in msg  # initial + 2 retries
    finally:
        httpx.Client.__init__ = original_init


def test_explicit_mock_mode_works():
    """Explicit mock mode works without any credentials."""
    judge = LLMJudge(provider="mock", model="mock-judge")
    result = judge.judge_pointwise(
        input_text="What is 2+2?",
        output="4",
        expected_output="4",
    )

    assert result.provider == "mock"
    assert result.provider_mode == "mock"
    assert result.api_call_count == 0
    assert result.overall_score > 0


def test_no_credentials_in_error_message():
    """Error messages never contain API keys."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"error": {"message": "Invalid key sk-1234567890"}}
        )

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-1234567890",
        max_retries=0,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        try:
            judge._openai_compatible_call("test prompt")
            raise AssertionError("expected JudgeError")
        except JudgeError as exc:
            msg = str(exc)
            assert "sk-1234567890" not in msg  # credentials never leaked
    finally:
        httpx.Client.__init__ = original_init


def test_provider_mode_is_real_for_openai_compatible():
    """openai_compatible provider reports provider_mode='real'."""
    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-test123",
    )
    assert judge.provider == "openai_compatible"
    assert judge.provider_mode == "real"


def test_provider_mode_is_mock_for_mock():
    """mock provider reports provider_mode='mock'."""
    judge = LLMJudge(provider="mock", model="mock-judge")
    assert judge.provider == "mock"
    assert judge.provider_mode == "mock"


def test_api_call_count_tracked():
    """API call count is tracked for real provider calls."""
    call_count = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"winner": "A"}'}}]}
        )

    transport = _make_transport(handler)

    judge = LLMJudge(
        provider="openai_compatible",
        model="gpt-3.5-turbo",
        base_url="http://localhost:8000/v1",
        api_key="sk-test123",
        max_retries=0,
    )

    original_init = httpx.Client.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._transport = transport

    httpx.Client.__init__ = patched_init

    try:
        result = judge.judge_pairwise(
            input_text="Test input?",
            output_a="Answer A",
            output_b="Answer B",
        )
        assert judge.api_call_count == 1
        assert result.api_call_count == 1
        assert result.provider == "openai_compatible"
        assert result.provider_mode == "real"
    finally:
        httpx.Client.__init__ = original_init
