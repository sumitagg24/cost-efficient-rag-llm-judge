"""Grounded LLM generation with citations.

The generator receives retrieved chunks and is instructed to answer *only* from
the supplied evidence, to cite the actual source chunks, and to state plainly
when no relevant context is available.  Citations reference chunk indices
([1], [2], ...) mapped back to source documents.

Two providers:
- ``mock`` (default): deterministic, no API key; builds an answer from the
  retrieved context.  Used when no LLM credentials are available.
- ``openai_compatible``: calls an OpenAI-compatible chat-completions endpoint.
  When explicitly selected, provider failures are raised as ``GenerationError``
  and never silently fall back to mock.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

import httpx

from rag.config import settings
from rag.retrieval.retriever import ChunkRecord


# ---------------------------------------------------------------------- #
# Extractive fallback helpers
# ---------------------------------------------------------------------- #
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    how i if in into is it its may me might must my no not of on or our should so than
    that the their them then there these they this those to was we were what when where
    which who whom why will with would you your acme""".split()
)

def _keywords(text: str) -> List[str]:
    return [
        w
        for w in _WORD_RE.findall((text or "").lower())
        if w not in _STOPWORDS and len(w) > 2
    ]

def _sentences(text: str) -> List[str]:
    parts = _SENTENCE_SPLIT_RE.split((text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) >= 25]



class GenerationError(Exception):
    """Raised when the configured generation provider fails.

    Never silently falls back to mock when a real provider is explicitly
    configured.  Original error details are preserved without exposing
    credentials.
    """

    pass


@dataclass
class GenerationResult:
    answer: str
    citations: List[dict] = field(default_factory=list)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    model: str = ""
    latency_ms: float = 0.0
    provider: str = "mock"
    api_call_count: int = 0
    error: Optional[str] = None


def _format_context(chunks: List[ChunkRecord]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.document_name
        loc = f"page {chunk.page}" if chunk.page is not None else "chunk"
        lines.append(f"[{i}] (source: {source}, {loc}) {chunk.content}")
    return "\n\n".join(lines)


def _build_prompt(question: str, chunks: List[ChunkRecord]) -> str:
    if not chunks:
        return (
            "You are a careful assistant. Answer the question using only the "
            "supplied evidence. If no relevant evidence is supplied, say that "
            "the answer cannot be determined from the provided context. Do not "
            "invent facts or citations.\n\n"
            f"Question: {question}\n\n"
            "Retrieved context: (none)\n"
            "Answer:"
        )
    context = _format_context(chunks)
    return (
        "You are a careful assistant. Answer the question using ONLY the "
        "supplied evidence below.\n"
        "- Cite the sources you use as [1], [2], ... matching the numbered "
        "context items.\n"
        "- Do not invent citations or sources.\n"
        "- If the evidence is insufficient, say so explicitly.\n"
        "- If the evidence conflicts, report the conflict rather than picking "
        "one side unsupported.\n"
        "- Keep the answer separate from citation metadata.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Answer:"
    )


class GroundedGenerator:
    def __init__(self) -> None:
        self.provider = settings.llm_provider
        self.model = settings.llm_model

    def generate(
        self,
        question: str,
        chunks: List[ChunkRecord],
    ) -> GenerationResult:
        start = time.perf_counter()
        if self.provider == "openai_compatible":
            try:
                result = self._generate_openai_compatible(question, chunks)
            except GenerationError as exc:
                result = GenerationResult(
                    answer="",
                    citations=[],
                    model=self.model,
                    provider="openai_compatible",
                    api_call_count=0,
                    error=str(exc),
                )
        else:
            result = self._generate_mock(question, chunks)
        result.latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return result

    # ------------------------------------------------------------------ #
    # Mock provider (deterministic, credentials-free)
    # ------------------------------------------------------------------ #
    def _generate_mock(
        self, question: str, chunks: List[ChunkRecord]
    ) -> GenerationResult:
        citations = [
            {
                "citation_index": i + 1,
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "document_name": c.document_name,
                "chunk_index": c.chunk_index,
                "page": c.page,
                "score": c.score,
            }
            for i, c in enumerate(chunks)
        ]

        if not chunks:
            answer = (
                "I could not find any relevant context in the document corpus "
                "to answer this question. The answer cannot be determined from "
                "the provided evidence."
            )
            return GenerationResult(
                answer=answer,
                citations=[],
                model=self.model,
                provider="mock",
            )

        # Deterministic *extractive* answer: select the sentences from the
        # retrieved chunks that best cover the question, quote them verbatim,
        # and cite the chunk each one came from.  Because every sentence is
        # copied from a supplied chunk, the answer is grounded by construction
        # -- there is no generated prose that could drift from the evidence.
        question_terms = set(_keywords(question))
        scored: List[tuple] = []
        for idx, chunk in enumerate(chunks, start=1):
            for pos, sentence in enumerate(_sentences(chunk.content)):
                terms = set(_keywords(sentence))
                if not terms:
                    continue
                overlap = len(terms & question_terms)
                if overlap == 0:
                    continue
                coverage = overlap / max(1, len(question_terms))
                # Prefer earlier chunks and earlier sentences on ties.
                scored.append((coverage, -idx, -pos, sentence, idx))

        if not scored:
            # Retrieved chunks share no content words with the question.
            answer = (
                "The retrieved context does not contain an explicit answer to "
                "this question. The answer cannot be determined from the "
                "provided evidence."
            )
            return GenerationResult(
                answer=answer,
                citations=[],
                model=self.model,
                provider="mock",
            )

        scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)

        seen = set()
        selected: List[tuple] = []
        for coverage, _neg_idx, _neg_pos, sentence, idx in scored:
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            selected.append((sentence, idx))
            if len(selected) >= 3:
                break

        # Re-emit in source order so the answer reads coherently.
        selected.sort(key=lambda t: t[1])
        answer = " ".join(f"{sentence} [{idx}]" for sentence, idx in selected)
        cited = {idx for _s, idx in selected}
        return GenerationResult(
            answer=answer,
            citations=[c for c in citations if c["citation_index"] in cited],
            model=self.model,
            provider="mock",
        )

    # ------------------------------------------------------------------ #
    # OpenAI-compatible provider
    # ------------------------------------------------------------------ #
    def _generate_openai_compatible(
        self, question: str, chunks: List[ChunkRecord]
    ) -> GenerationResult:
        base_url = settings.llm_base_url
        if not base_url:
            raise ValueError(
                "RAG_LLM_BASE_URL is required for openai_compatible provider"
            )
        api_key = settings.llm_api_key

        citations = [
            {
                "citation_index": i + 1,
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "document_name": c.document_name,
                "chunk_index": c.chunk_index,
                "page": c.page,
                "score": c.score,
            }
            for i, c in enumerate(chunks)
        ]

        prompt = _build_prompt(question, chunks)

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a careful assistant that answers only from "
                        "supplied evidence and cites sources as [1], [2], ...."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
        }

        timeout = settings.llm_timeout
        max_retries = settings.llm_max_retries

        last_error: Optional[str] = None
        data = None
        api_call_count = 0
        for attempt in range(max_retries + 1):
            api_call_count += 1
            try:
                with httpx.Client(timeout=timeout) as client:
                    response = client.post(
                        f"{base_url.rstrip('/')}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()
                    break
            except httpx.HTTPStatusError as exc:
                # Capture HTTP error details without exposing credentials.
                last_error = f"HTTP {exc.response.status_code}"
                if attempt < max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except httpx.ConnectError as exc:
                last_error = "connection refused"
                if attempt < max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except httpx.TimeoutException as exc:
                last_error = "request timeout"
                if attempt < max_retries:
                    time.sleep(0.5 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001
                # Sanitize: never include API key or URL in error message.
                last_error = type(exc).__name__
                if attempt < max_retries:
                    time.sleep(0.5 * (attempt + 1))

        if data is None:
            # Real provider explicitly configured but all retries exhausted.
            # Never silently fall back to mock.
            raise GenerationError(
                f"LLM provider failed after {api_call_count} attempt(s): "
                f"{last_error or 'unknown error'}"
            )

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        answer = message.get("content", "").strip()
        usage = data.get("usage", {})
        return GenerationResult(
            answer=answer,
            citations=citations,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            model=data.get("model", self.model),
            provider="openai_compatible",
            api_call_count=api_call_count,
        )


__all__ = ["GroundedGenerator", "GenerationResult", "_build_prompt"]
