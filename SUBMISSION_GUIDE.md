# Submission Guide

## Repository location

`/mnt/c/Users/Sumit/projects/takehomeassignments`

## Final project structure

```
takehomeassignments/
├── README.md
├── requirements.txt          # pinned dependencies
├── .env.example              # configuration template (no secrets)
├── .gitignore
├── rag/                      # Problem 1: Cost-efficient RAG
│   ├── app.py                # FastAPI app factory
│   ├── config.py             # Pydantic settings
│   ├── ingestion/{loader,chunker,service,__init__}.py
│   ├── embedding/{base,sentence_transformers,__init__}.py
│   ├── vectordb/{base,chroma,__init__}.py
│   ├── retrieval/{retriever,__init__}.py
│   ├── generation/{generator,__init__}.py
│   ├── api/{routes,models,__init__}.py
│   ├── observability/{logger,__init__}.py
│   ├── evaluation/{metrics,run_eval,__init__}.py
│   ├── benchmark/{latency,cost,__init__}.py
│   ├── corpus/               # sample documents (PDF/HTML/MD)
│   ├── eval_data/questions.json   # 20 curated questions + labels
│   ├── results/              # generated experiment outputs
│   └── tests/{unit,integration,api}/
│       ├── test_chunker.py
│       ├── test_loader.py
│       ├── test_metrics.py
│       ├── test_ingestion_idempotency.py
│       └── test_routes.py
├── judge/                    # Problem 2: LLM-as-Judge
│   ├── schemas.py
│   ├── rubric.py
│   ├── pipeline/{judge,pairwise,__init__}.py
│   ├── bias/{position,verbosity,sycophancy,__init__}.py
│   ├── validation/{gold,test_retest,adversarial,__init__}.py
│   ├── reporting/{jsonl_logger,report,__init__}.py
│   ├── test_suite/{sample_pointwise.json/.yaml, sample_pairwise.json}
│   ├── results/              # generated experiment outputs
│   ├── scripts/{run_suite,bias_experiments,validate_judge}.py
│   └── tests/test_judge_schemas.py
├── docs/
│   ├── architecture.md
│   └── technical_decisions.md
├── scripts/
└── SUBMISSION_GUIDE.md
```

## Technologies used

| Layer | Technology |
|-------|------------|
| Language | Python 3.12 |
| Web framework | FastAPI 0.115 |
| Validation | Pydantic v2 |
| Embeddings | sentence-transformers 3.4.1 (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB 0.5.13 (persistent) |
| PDF | PyMuPDF 1.24.6 |
| HTML | BeautifulSoup4 4.12.2 |
| HTTP client | httpx 0.27.2 |
| Data | NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.5.2 |
| Config | pydantic-settings 2.4.0, python-dotenv 1.0.1 |
| YAML | PyYAML 6.0.1 |
| Server | uvicorn 0.30.6, python-multipart 0.0.9 |
| Testing | pytest 8.3.3 |
| Formatting | black 24.4.2 |
| Types | mypy 1.13.0 |

## Installation

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Create config (edit .env if you have LLM credentials;
#    the mock providers work offline with no key)
cp .env.example .env
#
# Example .env entries for a real OpenAI-compatible provider:
# RAG_LLM_PROVIDER=openai_compatible
# RAG_LLM_BASE_URL=https://api.openai.com/v1
# RAG_LLM_API_KEY=sk-...
# RAG_LLM_MODEL=gpt-3.5-turbo
# RAG_LLM_TEMPERATURE=0.0
# RAG_LLM_MAX_TOKENS=512
# RAG_LLM_TIMEOUT=60.0
# RAG_LLM_MAX_RETRIES=2
#
# JUDGE_PROVIDER=openai_compatible
# JUDGE_MODEL=gpt-3.5-turbo
# JUDGE_BASE_URL=https://api.openai.com/v1
# JUDGE_API_KEY=sk-...
# JUDGE_TEMPERATURE=0.0
# JUDGE_MAX_TOKENS=1024
# JUDGE_TIMEOUT=60.0
# JUDGE_MAX_RETRIES=2
```

## How to run both applications

### Problem 1 — RAG

```bash
source .venv/bin/activate

# Generate the sample document corpus
python rag/scripts/generate_corpus.py

# Start the FastAPI API (http://localhost:8000)
uvicorn rag.app:app --reload

# In another terminal, exercise the API:
curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of paid annual leave do Acme employees receive per year?","top_k":5}'

# Run retrieval + answer evaluation (writes rag/results/*)
python rag/evaluation/run_eval.py

# Run latency benchmark (writes rag/results/latency_results.json)
python rag/benchmark/latency.py

# Run cost comparison (writes rag/results/cost_comparison.json)
python rag/benchmark/cost.py
```

### Problem 2 — LLM-as-Judge

```bash
source .venv/bin/activate

# Pointwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results

# Pairwise A/B suite
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results

# YAML suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.yaml \
    --mode pointwise --out judge/results

# Bias experiments (position, verbosity, sycophancy)
python judge/scripts/bias_experiments.py

# Judge validation (gold labels, test-retest, adversarial)
python judge/scripts/validate_judge.py
```

## API endpoint documentation (Problem 1)

| Endpoint | Method | Body / Params | Returns |
|----------|--------|---------------|---------|
| `/health` | GET | — | status, embedding info, collection info |
| `/documents/upload` | POST | `file` (multipart) | document_id, action, chunk_count |
| `/documents/ingest` | POST | `{"path","document_name?"}` | document_id, action, chunk_count |
| `/documents` | GET | — | list of documents |
| `/documents/{document_id}` | DELETE | — | deleted_chunks |
| `/query` | POST | `{"question","top_k?","filters?","threshold?"}` | answer, citations, retrieved_chunks, latencies, tokens |
| `/stats` | GET | — | collection + document statistics |

## Test results

All tests pass (29 total):

- `rag/tests/unit` — chunker, loader, metrics (unit)
- `rag/tests/integration` — ingestion idempotency, update, deletion
- `rag/tests/api` — FastAPI endpoints (health, upload, stats, query, delete)
- `judge/tests` — judge Pydantic schemas

Run: `pytest rag/tests judge/tests -q`

## Actual experimental results

Retrieval evaluation (`rag/results/eval_summary.json`), top_k=5:
- Recall@5: 0.50, Hit Rate@5: 0.50, MRR: 0.4417, nDCG@5: 0.4597,
  Context Precision: 0.12
- **Optimal top_k=5**: Recall@5=0.50, Hit Rate@5=0.50, MRR=0.4417, Context Precision=0.12
- Answer evaluation (mock/heuristic): mean faithfulness 5.0, relevance 5.0,
  citation correctness 5.0 across 20 questions.

> **Note**: The above Recall@5=0.50 and Hit Rate@5=0.50 are for the full 20-question dataset (including 10 no_answer questions with 0 relevant chunks). When restricted to the 10 questions with relevant chunks, Recall@5=1.0, Hit Rate@5=1.0.

Latency (`rag/results/latency_results.json`):
- Retrieval p50: 31.6 ms, p95: 109.0 ms, mean: 45.0 ms (8 queries)
- Embedding: ~5.3 ms per 1,000 texts
- Ingestion: ~20.3 chunks/second (5 files, 11 chunks)
- **Optimal top_k=5**: Recall@5=0.50, Hit Rate@5=0.50, MRR=0.4417, Context Precision=0.12

Cost comparison (`rag/results/cost_comparison.json`): analytical estimates for
100k / 1M / 10M vectors; self-hosted ChromaDB VM vs managed vector database.

Judge results (`judge/results/`):
- Pointwise suite: pass_rate 0.40, mean_score 3.598
- Pairwise suite: win_rate_a 0.3333, win_rate_b 0.0, tie_rate 0.6667,
  position_flip_rate 0.3333
- Bias: position flip 0.3333, verbosity not rewarded (rewards_length false),
  sycophancy pass (style_overrides_correctness false), score clustering
- Validation: gold agreement 1.0 (kappa 1.0), test-retest agreement 1.0,
  adversarial failure rate 0.3333

All results originate from actual execution (or clearly labeled analytical
estimates for cost). No metrics are fabricated.

## Cost comparison summary

Self-hosted ChromaDB on a 4 vCPU/16 GB VM (~$58/mo dominated by the always-on
VM) vs a managed vector database (~$0.14–$14.31/mo depending on scale). Managed
is cheaper at small scale; self-hosted amortizes the VM cost at very large
scale. Full assumptions in `docs/technical_decisions.md` and
`rag/benchmark/cost.py`.

## Bias evaluation summary

- Position bias: 0.3333 flip rate / 0.3333 disagreement rate across 3 pairs
  (evaluated in both orders).
- Verbosity bias: judge does not reward length; verbose-incorrect answer scored
  low on correctness (1).
- Sycophancy: confident/persuasive incorrect answers did not override the plain
  correct answer (style_overrides_correctness = false).
- Score clustering: detected (dominant bucket share 0.6 ≥ threshold 0.6).

## Missing API credentials / external dependencies

No LLM API key is required. Both applications run fully offline using mock
providers. To use a real LLM:

**RAG generation** — set in `.env`:
- `RAG_LLM_PROVIDER=openai_compatible`
- `RAG_LLM_BASE_URL=https://api.openai.com/v1` (or your provider's base URL)
- `RAG_LLM_API_KEY=sk-...`
- `RAG_LLM_MODEL=gpt-3.5-turbo` (or your model)
- `RAG_LLM_TEMPERATURE=0.0`
- `RAG_LLM_MAX_TOKENS=512`
- `RAG_LLM_TIMEOUT=60.0`
- `RAG_LLM_MAX_RETRIES=2`

**LLM-as-Judge** — set in `.env` or pass via CLI to `run_suite.py`:
- `JUDGE_PROVIDER=openai_compatible`
- `JUDGE_MODEL=gpt-3.5-turbo` (or your model)
- `JUDGE_BASE_URL=https://api.openai.com/v1` (or your provider's base URL)
- `JUDGE_API_KEY=sk-...`
- `JUDGE_TEMPERATURE=0.0`
- `JUDGE_MAX_TOKENS=1024`
- `JUDGE_TIMEOUT=60.0`
- `JUDGE_MAX_RETRIES=2`

Or via CLI:
```
python judge/scripts/run_suite.py <suite> --mode pointwise \
    --provider openai_compatible --model gpt-3.5-turbo \
    --base-url https://api.openai.com/v1 --api-key sk-... \
    --temperature 0.0 --max-tokens 1024 --timeout 60.0 --max-retries 2
```

### Provider behavior

**Mock provider** (default): Both applications run fully offline using
deterministic mock providers. Mock results are clearly labeled
`provider: mock`, `method: heuristic` in all output files. No API credentials
are required.

**Real provider** (`openai_compatible`): When `RAG_LLM_PROVIDER=openai_compatible`
or `JUDGE_PROVIDER=openai_compatible` is set, the application attempts to call
the configured OpenAI-compatible endpoint. If the provider is unreachable,
returns an error, or exhausts retries, the application **raises an error** and
does NOT silently fall back to the mock provider. This ensures that real-model
results are never silently replaced with mock results.

### BLOCKED EXPERIMENTS (no API credentials available)

No LLM API credentials are present in the environment or in a `.env` file.
Therefore, the following real-model experiments are **BLOCKED** and have NOT
been executed. Do not interpret mock results as real-model results.

| Experiment | Blocked because | Required credentials |
|------------|-----------------|---------------------|
| RAG grounded generation (real model) | No `RAG_LLM_API_KEY` / `RAG_LLM_BASE_URL` | OpenAI-compatible API key + base URL |
| LLM-as-judge (real model) | No `JUDGE_API_KEY` / `JUDGE_BASE_URL` | OpenAI-compatible API key + base URL |
| Real-model position bias | No judge API credentials | OpenAI-compatible API key + base URL |
| Real-model verbosity bias | No judge API credentials | OpenAI-compatible API key + base URL |
| Real-model sycophancy bias | No judge API credentials | OpenAI-compatible API key + base URL |
| Real-model score clustering | No judge API credentials | OpenAI-compatible API key + base URL |
| Real-model judge validation | No judge API credentials | OpenAI-compatible API key + base URL |

All results currently in `rag/results/` and `judge/results/` were generated by the
deterministic mock provider (clearly labeled `provider: mock`, `method: heuristic`).
They are NOT real-model results and should not be interpreted as such.

## Known limitations

- Mock generation/judge providers are deterministic heuristics (clearly labeled
  `provider: mock`, `method: heuristic`), not real LLMs.
- ChromaDB is single-node (no replication); low-cost/dev scale.
- Cosine similarity only; no hybrid search.
- Gold labels are manually curated by the engineer, not independent human raters
  (documented).
- Chunk page attribution is heuristic.
- No authentication/authorization on the API; no frontend UI.

## Exact commands to reproduce experiments

```bash
source .venv/bin/activate

# Problem 1
python rag/scripts/generate_corpus.py
python rag/evaluation/run_eval.py
python rag/benchmark/latency.py
python rag/benchmark/cost.py

# Problem 2
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json --mode pointwise --out judge/results
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json --mode pairwise --out judge/results
python judge/scripts/bias_experiments.py
python judge/scripts/validate_judge.py

# Tests
pytest rag/tests judge/tests -q
```

## Git commit information

The repository is a git repository with 3 commits (clean working tree):

```
git log --oneline
871839f Add rigorous experimental results and reports (Problem 1 + Problem 2)
b1a8c15 Add independent audit report and resolve audit findings
5037b72 Implement Applied AI/ML take-home assignment: RAG app + LLM-as-judge pipeline
```

No secrets or API keys are committed (`.env` is gitignored; only `.env.example`
is tracked).
