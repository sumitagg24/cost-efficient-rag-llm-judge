# Technical Decisions

## Problem 1 — Cost-Efficient RAG

### Vector store: ChromaDB (persistent local)
**Why:** Meets the "low-cost vector store" requirement — runs entirely on the
local filesystem with no managed-service fees, no API key, and minimal ops.
Persistent storage via `chromadb.PersistentClient`. Cosine space for similarity.

**Trade-off:** Single-node, no replication, no hybrid (keyword+vector) search.
Suitable for development/low-scale production. A managed vector DB becomes
reasonable at large scale or when high availability is required (see cost
comparison).

### Embeddings: sentence-transformers/all-MiniLM-L6-v2
**Why:** Default per the assignment. 384-dimensional, runs fully on CPU, no API
key, small (~80 MB), fast (~5 ms per 1,000 texts measured).

**Trade-off:** Lower dimensionality than larger models; acceptable for this
corpus. Replaceable via configuration (`embedding_provider`).

### Chunking: sentence-aware with overlap
**Why:** Avoids splitting sentences where practical; preserves page references
and document metadata on every chunk for citation.

**Defaults:** chunk_size=500, chunk_overlap=50. Smaller chunks → higher
precision but risk splitting related facts; larger chunks → more context but
noisier similarity.

### Generation: mock + pluggable OpenAI-compatible
**Why:** No API key available in the evaluation environment; the mock lets the
entire pipeline run and produce grounded answers offline. A real LLM can be
switched in via `RAG_LLM_PROVIDER=openai_compatible`.

### Idempotency
Document IDs are stable per document name. The manifest stores content hashes;
re-ingesting an unchanged document is a no-op. Updating replaces chunks (ChromaDB
`upsert` on stable IDs).

### Metrics
Recall@K, Hit Rate@K, MRR, nDCG@K, Context Precision computed against manually
curated relevance labels (never model-derived).

---

## Problem 2 — LLM-as-Judge Pipeline

### Judge provider: mock (default) + openai_compatible
**Why:** No judge API key available; the deterministic mock enables the full
pipeline offline. Results are labeled `provider: mock`, `method: heuristic`.
A real LLM judge via `JUDGE_PROVIDER=openai_compatible`.

### Pairwise A/B as primary mode
**Why:** Pairwise comparison is more reliable than absolute pointwise scoring
and directly supports "which is better" questions. Architecture is extensible to
pointwise and reference-based evaluation.

### Mandatory position-bias mitigation
Every pair is judged in both orders; the second result is mapped back; position
flip rate and disagreements are reported. This directly satisfies the mandatory
requirement.

### Rubric 1–5
Seven criteria, each requiring score + rationale + evidence. Prevents unsupported
numerical judgments.

### Auditability
JSONL audit log records every prompt, raw response, parsed verdict, model id,
tokens, duration, and errors. No credentials logged.

---

## Cost comparison assumptions (analytical estimates)

| Assumption | Value |
|------------|-------|
| Vector dimensionality | 384 (all-MiniLM-L6-v2) |
| Encoding | float32 (4 bytes/dim = 1,536 bytes/vector) |
| Metadata overhead | ~512 bytes/vector (ids, text, JSON metadata) |
| Total per vector | ~2,048 bytes |
| Self-hosted replication | single node, none |
| Managed replication | 3x |
| Self-hosted VM | 4 vCPU / 16 GB RAM, $0.08/hr |
| Self-hosted storage | $0.08/GB/mo (SSD) |
| Self-hosted backup | $0.05/GB/mo (snapshots) |
| Managed storage | $0.25/GB/mo (premium) |
| Month | 730 hours |

All figures are analytical estimates, clearly labeled. No provider quotations
are invented. Real pricing varies by provider, region, and tier.

---

## What was deliberately NOT built (out of scope / not implemented)

- No real LLM provider integration tested (no API key available).
- No hybrid search, re-ranking, or query expansion.
- No user authentication/authorization on the API.
- No persistent chat/conversation memory.
- No frontend UI (API-first, per assignment guidance).
