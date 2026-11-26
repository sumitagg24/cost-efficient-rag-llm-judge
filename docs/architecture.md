# Architecture

This repository contains two independent applications:

1. **Problem 1 — Cost-Efficient RAG Application** (`rag/`)
2. **Problem 2 — LLM-as-Judge Evaluation Pipeline** (`judge/`)

They share only the repository root, `requirements.txt`, `.env`, and the Python
virtual environment. Each can run independently.

---

## Problem 1 — RAG Application Architecture

### Layering

```
Presentation (FastAPI)  →  api/routes.py
Orchestration           →  ingestion/service.py, retrieval/retriever.py,
                          generation/generator.py
Domain                  →  ingestion/{loader,chunker}.py,
                          embedding/{base,sentence_transformers}.py,
                          vectordb/{base,chroma}.py
Observability           →  observability/logger.py
```

### Data flow

1. **Ingest:** `loader.load_document` (PDF/HTML/MD) → `DocumentInput`
   → `chunker.chunk_text` → `Chunk[]` → `embedding.embed_texts` → vectors
   → `vectordb.upsert_chunks` (ChromaDB, deterministic chunk IDs → idempotent).
2. **Query:** `retriever.retrieve` embeds the query → ChromaDB cosine search
   (top-k, filters, threshold) → `ChunkRecord[]` with scores
   → `generator.generate` builds a grounded prompt → LLM (mock or real)
   → answer + citations.
3. **Observe:** every query logged to `rag/data/query_log.jsonl` (no document
   contents, no API keys).

### Key design decisions

- **Abstraction boundaries:** `EmbeddingProvider` and `VectorStore` are abstract
  base classes, so the embedding model or vector database can be swapped without
  touching the rest of the application.
- **Deterministic IDs:** document IDs are stable per document name; chunk IDs
  hash document id + index + content. This makes re-ingestion idempotent
  (ChromaDB `upsert` on the same ID overwrites) and updates replace chunks.
- **Cosine space:** ChromaDB collection uses `hnsw:space: cosine`; distances are
  converted to [0,1] similarity scores.
- **No API key required:** `sentence-transformers/all-MiniLM-L6-v2` runs on CPU;
  the mock generator needs no credentials. Real LLM via `RAG_LLM_PROVIDER=openai_compatible`.

### Extensibility

To add another vector database, implement `VectorStore` (see
`vectordb/base.py`) and instantiate it in `api/routes.py` `_get_vector_store`.
To add another embedding provider, implement `EmbeddingProvider` and wire it in
`embedding/build_embedding_provider`.

---

## Problem 2 — LLM-as-Judge Pipeline Architecture

### Layering

```
CLI (scripts/run_suite.py)  →  validate suite (Pydantic)
                              →  judge engine (judge/pipeline)
                              →  bias / validation experiments
                              →  reporting (JSONL + JSON/MD)
```

### Pairwise A/B flow (with position bias mitigation)

For each case:
1. `judge.judge_pairwise(input, output_a, output_b)` → forward verdict.
2. `judge.judge_pairwise(input, output_b, output_a)` → reverse verdict.
3. Map reverse winner back (A↔B swapped).
4. Compare → agreement / position flip / mapped winner.

### Key design decisions

- **Strict verdict validation:** Pydantic models enforce score ranges (1–5) and
  winner values (A/B/tie/inconclusive). Malformed JSON is recovered by extracting
  the first `{…}` block; unrecoverable output raises `JudgeError`.
- **Retry + timeout:** `httpx.Client` with configurable timeout and retry with
  backoff for the `openai_compatible` provider.
- **Auditability:** every judgment is appended to `audit.jsonl` before the
  response is returned, so a crashed run still leaves a partial audit trail.
- **Credentials never logged:** API keys are read from settings/env but never
  written to the audit log or reports.

---

## Shared conventions

- Python 3.11+, type hints on all public functions.
- Pydantic v2 for runtime validation at boundaries (API requests, judge inputs).
- Structured JSONL observability/audit logs.
- Environment-based configuration (`.env.example` template; real secrets never
  committed).
- Black formatting, mypy type checking, pytest for testing.
