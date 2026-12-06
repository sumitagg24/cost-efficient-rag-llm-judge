# Problem 1 — Cost-Efficient RAG Application

## Overview

A fully functional Retrieval-Augmented Generation (RAG) application built on a
**low-cost vector store**: ChromaDB with persistent local storage, and **Sentence
Transformers** (`all-MiniLM-L6-v2`, 384-dimensional) as a fully local, CPU-only
embedding model. No LLM API key is required to run — a deterministic mock
generation provider is used when no provider credentials are configured.

The application ingests documents (PDF, HTML, Markdown), splits them into
configurable chunks, generates embeddings, stores vectors, retrieves relevant
chunks, and generates grounded answers with citations.

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│   Documents     │────▶│  Ingestion   │────▶│   Embedding     │
│ (PDF/HTML/MD)   │     │  Service     │     │  (Sentence      │
└─────────────────┘     │  (load,      │     │  Transformers)  │
                        │   chunk)     │     └─────────┬───────┘
┌─────────────────┐     └──────────────┘             │
│   User Query    │──────────────────────────────────┴────▶ ┌──────────────┐
└─────────────────┘                                         │ Vector Store │
                                                            │ (ChromaDB)   │
┌─────────────────────────────────────────────────────────▶│ + Stats      │
│   Grounded Generation (mock or OpenAI-compatible LLM)     │              │
│   + Citations                                             └──────┬───────┘
└─────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │  Observability│
                              │ (JSONL log)   │
                              └───────────────┘
```

## Components

| Module | Responsibility |
|--------|----------------|
| `ingestion/loader.py` | PDF (PyMuPDF), HTML (BeautifulSoup), Markdown loading; file-type validation; empty/malformed handling |
| `ingestion/chunker.py` | Sentence-aware, overlap chunking with page attribution |
| `ingestion/service.py` | Idempotent ingestion, update, deletion, manifest |
| `embedding/base.py` | Pluggable `EmbeddingProvider` abstraction |
| `embedding/sentence_transformers.py` | Default `all-MiniLM-L6-v2` local embeddings |
| `vectordb/base.py` | `VectorStore` abstraction (swap-ready) |
| `vectordb/chroma.py` | ChromaDB persistent store, cosine space |
| `retrieval/retriever.py` | Query embedding, top-k search, threshold, latency |
| `generation/generator.py` | Grounded generation + citations (mock / openai_compatible) |
| `api/routes.py` | FastAPI endpoints |
| `observability/logger.py` | Per-query JSONL log |
| `evaluation/metrics.py` | Recall@K, Hit Rate@K, MRR, nDCG@K, Context Precision |
| `benchmark/latency.py` | Measured latency + ingestion benchmarks |
| `benchmark/cost.py` | Analytical cost comparison |

## Defaults (documented)

| Setting | Default | Rationale |
|---------|---------|-----------|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, fast CPU, no API key |
| Chunk size | 500 chars | Balances context fidelity vs retrieval precision |
| Chunk overlap | 50 chars | Preserves sentence boundary context across chunks |
| Top-k | 5 | Sufficient for grounded answers; keeps latency low |
| Relevance threshold | 0.0 | Return top-k even if weak; generator handles no-evidence |
| Embedding normalize | true | Cosine similarity in ChromaDB |

**Trade-offs:** Smaller chunks (≤256 chars) improve precision but risk splitting
related facts across chunks (hurting multi-chunk questions). Larger chunks (≥1000)
retain context but dilute similarity and increase noise. 500/50 is a sensible
middle ground for this corpus.

## API

Base URL: `http://localhost:8000`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health + embedding + collection info |
| `/documents/upload` | POST | Upload file (`multipart/form-data`, field `file`) and ingest |
| `/documents/ingest` | POST | Ingest a document already on disk (`{"path", "document_name?"}`) |
| `/documents` | GET | List ingested documents with chunk counts |
| `/documents/{document_id}` | DELETE | Delete a document and its chunks |
| `/query` | POST | `{"question", "top_k?", "filters?", "threshold?"}` → answer + citations |
| `/stats` | GET | Collection + document statistics |

Query response includes: `answer`, `citations`, `retrieved_chunks`,
`retrieval_latency_ms`, `generation_latency_ms`, `total_latency_ms`,
`prompt_tokens`, `completion_tokens`, `total_tokens`, `model`,
`embedding_model`, `top_k`, `threshold`.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in LLM creds if desired; mock works offline
python rag/scripts/generate_corpus.py
uvicorn rag.app:app --reload   # API on http://localhost:8000
python rag/evaluation/run_eval.py   # retrieval + answer evaluation
python rag/benchmark/latency.py     # measured latency
python rag/benchmark/cost.py        # analytical cost comparison
pytest rag/tests                    # unit + integration + API tests
```

## Idempotency

Document IDs are stable per document name. Re-ingesting an unchanged document
(content hash unchanged) is a no-op — no new vectors. Updating a document
replaces its chunks (count stays stable per document). Deletion removes all
chunks for a document.

## Evaluation dataset

`rag/eval_data/questions.json` — 20 manually curated questions with categories:

- straightforward_factual (q01–q04, q06–q08, q10–q16)
- multi_chunk (q05, q09)
- careful_grounding (q09, q19)
- no_answer (q17, q18)
- cross_document (q04, q20)

Relevance labels connect each question to relevant document(s) + snippet, written
by hand against the corpus — never derived from model-generated retrieval.

## Metrics

Computed per question against curated labels, then macro-averaged:

- **Recall@K** = relevant retrieved / total relevant
- **Hit Rate@K** = ≥1 relevant in top-K
- **MRR** = 1 / rank of first relevant chunk
- **nDCG@K** = DCG / IDCG (binary relevance)
- **Context Precision** = relevant retrieved / total retrieved

## Measured results

Run `python rag/evaluation/run_eval.py`. Example output (top_k=5, mock provider):

```json
{
  "retrieval": {
    "recall": 0.5, "hit_rate": 0.5, "mrr": 0.4417,
    "ndcg": 0.4597, "context_precision": 0.12
  },
  "answer": {
    "total_questions": 20, "provider": "mock",
    "mean_faithfulness": 5.0, "mean_answer_relevance": 5.0,
    "mean_citation_correctness": 5.0, "judge_method": "heuristic"
  }
}
```

Answers are grounded: when no relevant context exists (q17, q18), the generator
states the answer cannot be determined.

## Cost comparison

`python rag/benchmark/cost.py` → `rag/results/cost_comparison.json`

Analytical estimates (384-dim float32, ~2KB/vector with metadata):

| Vectors | Self-hosted infra ($/mo) | Self-hosted TCO* ($/mo) | Managed ($/mo) | Cheaper on TCO |
|---------|--------------------------|--------------------------|----------------|----------------|
| 100,000 | 58.42 | 1,018.42 | 140.16 | managed |
| 1,000,000 | 58.65 | 1,018.65 | 140.16 | managed |
| 10,000,000 | 60.88 | 1,020.88 | 1,401.60 | self-hosted |

\*TCO adds 0.08 FTE of operations labour ($960/mo) to the infra line — the cost
most "local is free" comparisons omit. Infra alone favours self-hosting at
every size; with ops priced in, the crossover is around 10M vectors, where the
managed tier adds a second pod. See `benchmark/cost.py` and
`../submission/FINAL_SUBMISSION.md` §1.3.3 for full assumptions.

## Observability

Every query is logged to `rag/data/query_log.jsonl` (JSONL): timestamp, query
id, question, top_k, threshold, retrieval/generation/total latency, retrieved
chunk count, prompt/completion/total tokens, model, error, filters. Document
contents and API keys are never logged.

## Limitations

- Mock generation provider is deterministic heuristic — replace with a real LLM
  (set `RAG_LLM_PROVIDER=openai_compatible`) for production-quality answers.
- ChromaDB single-node: no replication, suitable for low-cost/dev scale.
- Cosine similarity only; no hybrid (keyword + vector) search.
- Chunk page attribution is heuristic.