# Applied AI/ML Engineering Take-Home Assignment

This repository contains a complete, working implementation of two independent
engineering problems:

1. **Problem 1 — Cost-Efficient RAG Application** (`rag/`)
2. **Problem 2 — LLM-as-Judge Evaluation Pipeline** (`judge/`)

Both applications are independent, runnable, and produce genuine experimental
results (no fabricated metrics).

---

## Repository layout

```
takehomeassignments/
├── rag/                  # Problem 1: Cost-efficient RAG application
│   ├── app.py            # FastAPI application factory
│   ├── config.py         # Configuration (Pydantic settings)
│   ├── ingestion/        # Document loading + chunking
│   ├── embedding/        # Pluggable embedding providers
│   ├── vectordb/         # Vector store abstraction + ChromaDB
│   ├── retrieval/        # Query embedding + similarity search
│   ├── generation/       # Grounded LLM generation with citations
│   ├── api/              # FastAPI routes + Pydantic schemas
│   ├── evaluation/       # Retrieval metrics (Recall@K, MRR, nDCG, ...)
│   ├── benchmark/        # Latency + cost benchmarks
│   ├── corpus/           # Sample document corpus (PDF/HTML/MD)
│   ├── eval_data/        # Manually curated evaluation dataset (20 questions)
│   ├── results/          # Generated experiment results
│   ├── tests/            # Unit / integration / API tests
│   ├── scripts/          # Corpus generator
│   └── README.md         # Problem 1 detailed documentation
├── judge/                # Problem 2: LLM-as-Judge evaluation pipeline
│   ├── pipeline/         # LLM judge client + pairwise A/B engine
│   ├── schemas.py        # Pydantic schemas
│   ├── rubric.py         # Documented 1-5 scoring rubric
│   ├── bias/             # Position, verbosity, sycophancy experiments
│   ├── validation/       # Gold-label agreement, test-retest, adversarial
│   ├── reporting/        # JSONL audit logger + JSON/Markdown reports
│   ├── test_suite/       # Sample JSON + YAML test suites
│   ├── results/          # Generated experiment results
│   ├── scripts/          # Suite runner + bias + validation runners
│   ├── tests/            # Schema tests
│   └── README.md         # Problem 2 detailed documentation
├── requirements.txt      # Pinned dependencies
├── .env.example          # Configuration template (no secrets)
├── .gitignore
└── submission/           # Final submission (the deliverable)
    ├── FINAL_SUBMISSION.md   # Answers to every template section
    ├── FINAL_SUBMISSION.pdf  # Rendered PDF
    ├── FINAL_SUBMISSION.docx # Rendered Word copy
    └── assets/               # Diagrams and screenshots
```

---

## Problem 1 — Cost-Efficient RAG Application

A fully functional Retrieval-Augmented Generation application using **ChromaDB**
(persistent local storage) and **Sentence Transformers** (`all-MiniLM-L6-v2`,
384-dim, runs fully on CPU, no API key required) as the low-cost vector store
and embedding backend.

**Capabilities**
- Ingest PDF, HTML, Markdown; validate file types; handle empty/malformed files.
- Configurable chunk size/overlap with sentence-aware chunking.
- Deterministic document + chunk IDs; idempotent ingestion (no duplicate vectors
  on re-ingest of unchanged documents); update replaces chunks; deletion supported.
- ChromaDB vector store behind an abstraction (swap-ready), with metadata
  filtering, similarity search, configurable top-k, deletion, collection stats.
- Retrieval with relevance threshold, latency measurement, source references.
- Grounded generation: answers only from supplied evidence, cites actual chunks,
  states when context is missing, handles conflicting evidence.
- FastAPI API: `GET /health`, `POST /documents/upload`, `POST /documents/ingest`,
  `GET /documents`, `DELETE /documents/{id}`, `POST /query`, `GET /stats`.
- Per-query observability (JSONL query log): latency, token usage, model, errors.
- RAG evaluation framework: 20 manually curated questions, relevance labels,
  Recall@K, Hit Rate@K, MRR, nDCG@K, Context Precision.
- Answer evaluation (LLM-as-judge where configured; heuristic when offline).
- Latency benchmark (p50/p95) + analytical cost comparison vs a managed vector DB.

**Quick start**
```bash
# create + activate venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# copy config (fill in LLM credentials if you have them; mock works offline)
cp .env.example .env

# generate the sample corpus
python rag/scripts/generate_corpus.py

# run the RAG API
uvicorn rag.app:app --reload

# run retrieval + answer evaluation
python rag/evaluation/run_eval.py

# run latency + cost benchmarks
python rag/benchmark/latency.py
python rag/benchmark/cost.py

# run tests
pytest rag/tests
```

See `rag/README.md` for full documentation, endpoints, results, and methodology.

---

## Problem 2 — LLM-as-Judge Evaluation Pipeline

An independent evaluation system that uses an LLM judge to assess model-generated
responses. Supports structured scoring, pairwise A/B comparisons, bias detection
and mitigation, and judge validation.

**Capabilities**
- JSON and YAML test suites validated with Pydantic (`input`, `model_output`,
  `expected_output`, `criteria`, `case_id`, `metadata`; two outputs for A/B).
- Pluggable judge client: `mock` (deterministic, credentials-free) or
  `openai_compatible` (any OpenAI-compatible endpoint). Retry, timeout,
  malformed-JSON recovery, strict verdict validation.
- Documented 1–5 rubric: Correctness, Faithfulness, Completeness, Instruction
  following, Clarity, Safety, Relevance — each with score, rationale, evidence.
- Pairwise A/B judging as primary mode; extensible to pointwise and
  reference-based.
- **Mandatory position-bias mitigation**: every pair judged A-vs-B and B-vs-A,
  second result mapped back, position flip rate and disagreements reported.
- Verbosity bias, sycophancy/style bias, score-clustering experiments.
- Judge validation: gold-label agreement, Cohen's kappa, test-retest
  consistency, adversarial failure rate.
- JSONL audit log (every prompt, raw response, parsed verdict, model, tokens,
  duration, errors — never credentials).
- JSON + Markdown suite-level reports.

**Quick start**
```bash
source .venv/bin/activate
pip install -r requirements.txt

# pointwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results

# pairwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results

# bias experiments
python judge/scripts/bias_experiments.py

# judge validation
python judge/scripts/validate_judge.py

# tests
pytest judge/tests
```

See `judge/README.md` for full documentation and results.

---

## Technology choices

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Language | Python 3.12 | Assigned environment |
| Web framework | FastAPI | Modern, type-hinted, Pydantic validation |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Local, CPU, no API key, 384-dim |
| Vector store | ChromaDB (persistent) | Low-cost, local, behind abstraction |
| Parsing | PyMuPDF, BeautifulSoup4 | PDF / HTML text extraction |
| Validation | Pydantic v2 | Runtime schema validation |
| Testing | pytest | Unit, integration, API tests |
| LLM client | httpx + OpenAI-compatible | Configurable provider, mock fallback |

---

## Experimental results

All reported results originate from actual execution (or clearly labeled
analytical estimates for the cost comparison). No metrics are fabricated.

Key measured results (mock/LLM provider offline):

**Retrieval evaluation** (18 answerable of 20 curated questions, top_k=5):
- Recall@5: 1.0000, Hit Rate@5: 1.0000, MRR: 0.9028, nDCG@5: 0.9174,
  Context Precision: 0.2556

**Latency** (8 queries, ChromaDB local):
- Retrieval p50: 33.470 ms, p95: 87.927 ms, mean: 43.936 ms
- Embedding: 8.811 ms per 1,000 texts
- Ingestion: 29.73 chunks/second

**Cost comparison** (analytical estimates, 384-dim float32):
Self-hosted ChromaDB on a 4 vCPU / 16 GB VM vs a managed vector database — see
`rag/results/cost_comparison.json`.

**Judge validation** (mock judge):
- Gold-label agreement: 1.0, Cohen's kappa: 1.0
- Test-retest agreement: 1.0, disagreement rate: 0.0
- Adversarial failure rate: 0.0 (0/3)

**Bias experiments** (mock judge):
- Position: flip rate 0.3333; accuracy 0.6667 → 0.8333, wrong-winner 0.3333 → 0.0000, abstain 0.1667
- Verbosity bias: not rewarded (rewards_length = false)
- Sycophancy: style does not override correctness (pass = true)
- Score clustering: detected (dominant bucket share 0.6)

Full results, assumptions and methodology are in
[`submission/FINAL_SUBMISSION.md`](submission/FINAL_SUBMISSION.md); the
individual `README.md` files cover each problem's internals.

---

## Requirements

Python 3.11+. Install with:

```bash
pip install -r requirements.txt
```

An LLM API key is **not required** — the `mock` providers let everything run
offline. Set `RAG_LLM_PROVIDER=openai_compatible` (or `JUDGE_PROVIDER`) and the
corresponding base URL/key to use a real LLM.

---

## License

Internal take-home assignment. Not for redistribution.