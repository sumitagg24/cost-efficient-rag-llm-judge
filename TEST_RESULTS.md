# Test Results

Repository: `/mnt/c/Users/Sumit/projects/takehomeassignments`
Date: 2026-11-26
Python: 3.12.3

## Summary

All tests pass. No failures.

| Suite | Tests | Passed | Failed | Skipped |
|-------|-------|--------|--------|---------|
| `rag/tests/unit` | 6 | 6 | 0 | 0 |
| `rag/tests/integration` | 4 | 4 | 0 | 0 |
| `rag/tests/api` | 7 | 7 | 0 | 0 |
| `judge/tests` | 12 | 12 | 0 | 0 |
| **Total** | **29** | **29** | **0** | **0** |

## Test Inventory

### Problem 1 — RAG (`rag/tests/`)

**Unit tests** (`rag/tests/unit/`)
- `test_chunker.py` — chunk size respected, overlap carried between chunks, chunk metadata (document id, chunk index, page), empty text returns no chunks
- `test_loader.py` — accepted/rejected file types, Markdown/HTML loading (script stripping), empty document rejection, malformed PDF rejection, missing file
- `test_metrics.py` — perfect retrieval, MRR by rank, no-relevant/no-retrieved edge cases, nDCG zero when nothing relevant retrieved, macro-average aggregation

**Integration tests** (`rag/tests/integration/`)
- `test_ingestion_idempotency.py` — re-ingesting unchanged document is a no-op (no duplicate vectors), updated document replaces chunks (count stable per document), document deletion removes chunks (re-delete returns 0)

**API tests** (`rag/tests/api/`)
- `test_routes.py` — `/health` (status ok, embedding provider + dimensionality 384), `/documents/upload` rejects unsupported type (415), upload Markdown → stats list → delete, `/query` returns answer/citations/latencies (no-context case), invalid top_k (422), threshold out of range (422)

### Problem 2 — LLM-as-Judge (`judge/tests/`)

- `test_judge_schemas.py` — TestCase validation, ABTestCase validation, PointwiseVerdict score bounds (1–5 enforced), PairwiseVerdict winner values (A/B/tie)

## How to Run

```bash
source .venv/bin/activate
pytest rag/tests judge/tests -q
```

## Results

```
29 passed, 35 warnings in ~2.5 min
```

Warnings are pre-existing and benign (chromadb telemetry posthog, torch CUDA driver version, Pydantic `model_fields` deprecation). None indicate a test failure.

## Static Analysis

| Tool | Scope | Result |
|------|-------|--------|
| `mypy --ignore-missing-imports` | `rag/` + `judge/` | Clean (0 issues, 63 files) |
| `black --check` | `rag/` + `judge/` + `scripts/` | Clean (0 files need reformatting) |

## Notes

- Both applications run fully offline using deterministic mock providers; no LLM API key is required.
- The mock providers are clearly labeled `provider: mock`, `method: heuristic` — they are not real LLM evaluations.
- Test data (sample corpus, evaluation dataset, judge test suites) is committed and reproducible.
