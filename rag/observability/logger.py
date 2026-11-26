"""Structured observability for RAG queries.

Writes one JSON object per query to a JSONL file.  Document contents and API
keys are intentionally never logged; only identifiers, latency, token counts
and error information are recorded.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

from rag.config import settings


@dataclass
class QueryEvent:
    """A single observed query execution."""

    timestamp: str
    query_id: str
    question: str
    top_k: int
    relevance_threshold: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    retrieved_chunk_count: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    model: str
    error: Optional[str] = None
    filters: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


class QueryLogger:
    """Thread-safe append-only JSONL query logger."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or settings.query_log_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def log(self, event: QueryEvent) -> None:
        line = json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def read(self) -> list[QueryEvent]:
        events: list[QueryEvent] = []
        if not os.path.exists(self.path):
            return events
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    events.append(QueryEvent(**data))
                except (json.JSONDecodeError, TypeError):
                    # Skip corrupt lines rather than failing observability reads.
                    continue
        return events


def new_query_id() -> str:
    return uuid.uuid4().hex


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = ["QueryEvent", "QueryLogger", "new_query_id", "now_iso"]
