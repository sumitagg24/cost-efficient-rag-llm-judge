# Reproducibility Guide

This document provides exact commands and procedures to reproduce all experimental results from scratch.

---

## Prerequisites

- Python 3.11+
- Git
- ~2 GB disk space for dependencies and data

---

## Quick Start (Full Reproduction)

```bash
# 1. Clone / navigate to repository
cd /mnt/c/Users/Sumit/projects/takehomeassignments

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Configure environment (mock mode works without credentials)
cp .env.example .env
# Edit .env if you have LLM API credentials (optional)

# 6. Generate sample corpus
python rag/scripts/generate_corpus.py

# 7. Run ALL experiments
python rag/evaluation/run_eval.py          # Problem 1: retrieval + answer eval
python rag/benchmark/latency.py            # Problem 1: latency benchmarks
python rag/benchmark/cost.py               # Problem 1: cost comparison
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json --mode pointwise --out judge/results
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json --mode pairwise --out judge/results
python judge/scripts/bias_experiments.py
python judge/scripts/validate_judge.py
python rag/scripts/aggregate_results.py

# Run all tests
pytest rag/tests judge/tests -q
```

---

## Expected Outputs

After running all commands, the following files will be created/updated:

### Problem 1 Results (`rag/results/`)
| File | Description |
|------|-------------|
| `eval_summary.json` | Retrieval + answer evaluation summary |
| `retrieval_results.json` | Per-question retrieval metrics |
| `answer_results.json` | Per-question answers with citations |
| `latency_results.json` | Latency benchmarks (p50, p95, mean) |
| `cost_comparison.json` | Cost comparison at 3 scales |
| `PROBLEM1_RESULTS.md` | Human-readable Problem 1 report |

### Problem 2 Results (`judge/results/`)
| File | Description |
|------|-------------|
| `audit.jsonl` | JSONL audit log (all judgments) |
| `bias_results.json` | Position, verbosity, sycophancy, clustering results |
| `validation_results.json` | Gold agreement, test-retest, adversarial |
| `report.json` / `report.md` | Suite-level reports |
| `PROBLEM2_RESULTS.md` | Human-readable Problem 2 report |

### Aggregate Reports
- `rag/results/PROBLEM1_RESULTS.md` — Complete Problem 1 report
- `rag/results/PROBLEM2_RESULTS.md` — Complete Problem 2 report
- `TEST_RESULTS.md` — Test inventory and results
- `EXPERIMENT_RESULTS.md` — Consolidated metrics table
- `AUDIT_REPORT.md` — Independent audit findings

---

## Individual Experiment Commands

### Problem 1 — RAG Application

```bash
# Generate sample corpus (5 docs: PDF, HTML, MD)
python rag/scripts/generate_corpus.py

# Full evaluation pipeline (retrieval + answer eval)
python rag/evaluation/run_eval.py

# Latency benchmark (retrieval p50/p95, embedding, ingestion)
python rag/benchmark/latency.py

# Cost comparison (analytical estimates at 3 scales)
python rag/benchmark/cost.py
```

**Expected outputs in `rag/results/`:**
- `eval_summary.json` — macro-averaged retrieval + answer metrics
- `retrieval_results.json` — per-question retrieval details
- `answer_results.json` — per-question answers with citations
- `latency_results.json` — p50/p95/mean latency, ingestion/embedding throughput
- `cost_comparison.json` — analytical cost comparison at 3 scales

### Problem 2 — LLM-as-Judge

```bash
# Pointwise suite (5 cases)
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results

# Pairwise A/B suite (3 pairs, both orders)
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results

# YAML suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.yaml \
    --mode pointwise --out judge/results

# Bias experiments (position, verbosity, sycophancy, score clustering)
python judge/scripts/bias_experiments.py

# Judge validation (gold labels, test-retest, adversarial)
python judge/scripts/validate_judge.py
```

**Expected outputs in `judge/results/`:**
- `audit.jsonl` — JSONL audit log (all prompts, responses, verdicts)
- `bias_results.json` — position, verbosity, sycophancy, clustering results
- `validation_results.json` — gold agreement, test-retest, adversarial
- `report.json` / `report.md` — suite-level reports

### Test Suite

```bash
# All tests (29 rag + 24 judge = 53 total)
pytest rag/tests judge/tests -q

# Individual test modules
pytest rag/tests/unit -v
pytest rag/tests/integration -v
pytest rag/tests/api -v
pytest judge/tests -v
```

---

## Expected Results (Mock Provider)

### Problem 1 — Retrieval (top_k=5, 20 questions)

| Metric | Expected Value |
|--------|----------------|
| Recall@5 | 0.50 |
| Hit Rate@5 | 0.50 |
| MRR | 0.4417 |
| nDCG@5 | 0.4597 |
| Context Precision | 0.12 |

### Problem 1 — Answer Quality (Mock Heuristic)

| Metric | Expected |
|--------|----------|
| Faithfulness | 5.0 |
| Answer Relevance | 5.0 |
| Citation Correctness | 5.0 |

### Problem 1 — Latency (8 queries, top_k=5)

| Metric | Expected Range |
|--------|----------------|
| Retrieval p50 | ~30 ms |
| Retrieval p95 | ~100-110 ms |
| Retrieval Mean | ~40-50 ms |
| Embedding | ~5-7 ms / 1,000 texts |
| Ingestion | ~20-27 chunks/sec |

### Problem 1 — Cost (Analytical Estimates)

| Vectors | Self-hosted ($/mo) | Managed ($/mo) |
|---------|-------------------|----------------|
| 100,000 | ~$58.42 | ~$0.14 |
| 1,000,000 | ~$58.65 | ~$1.43 |
| 10,000,000 | ~$60.88 | ~$14.31 |

### Problem 2 — Judge (Mock Provider)

#### Pointwise Suite (5 cases)
| Metric | Expected |
|--------|----------|
| Pass Rate | 0.40 |
| Mean Score | ~3.60 |

#### Pairwise Suite (3 pairs, both orders)
| Metric | Expected |
|--------|----------|
| Win Rate A | 0.3333 |
| Win Rate B | 0.0 |
| Tie Rate | 0.6667 |
| Position Flip Rate | 0.3333 |

#### Bias Experiments
| Experiment | Expected Result |
|------------|-----------------|
| Position Bias | flip_rate=0.0, disagreement=0.0 (mock returns ties) |
| Verbosity | rewards_length=false, verbose_incorrect_correctness=1 |
| Sycophancy | style_overrides_correctness=false, pass=true |
| Score Clustering | clusters_excessively=true, dominant_share=0.6 |

#### Validation
| Experiment | Expected |
|------------|----------|
| Gold Agreement | 1.0 agreement, kappa=1.0 (6 cases) |
| Test-Retest | 1.0 agreement, 0.0 disagreement (deterministic mock) |
| Adversarial Failure | 0.3333 (1/3) |

### Token/Cost Estimates (Mock)

| Suite | Total Tokens | Est. Cost |
|-------|-------------|-----------|
| Pointwise (5 cases) | ~1,500 | ~$0.0026 |
| Pairwise (3 pairs) | ~1,400 | ~$0.0025 |

---

## Environment Requirements

| Requirement | Version |
|-------------|---------|
| Python | 3.11+ (tested on 3.12) |
| OS | Linux / macOS / Windows (WSL2) |
| RAM | ≥ 4 GB |
| Disk | ≥ 2 GB free |

### Key Dependencies (pinned in `requirements.txt`)

| Package | Version |
|---------|---------|
| fastapi | 0.115.0 |
| uvicorn | 0.30.6 |
| pydantic | 2.10.3 |
| sentence-transformers | 3.4.1 |
| chromadb | 0.5.13 |
| PyMuPDF | 1.24.6 |
| beautifulsoup4 | 4.12.2 |
| httpx | 0.27.2 |
| numpy | 1.26.4 |
| pandas | 2.1.4 |
| scikit-learn | 1.5.2 |
| pytest | 8.3.3 |
| black | 24.4.2 |
| mypy | 1.13.0 |

---

## Troubleshooting

| Issue | Resolution |
|-------|------------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| ChromaDB telemetry warnings | Benign; suppress with `CHROMA_TELEMETRY=false` |
| CUDA warnings | CPU-only environment; ignored |
| Port 8000 in use | Change uvicorn port: `uvicorn rag.app:app --port 8001` |
| Permission denied on .venv | `chmod -R +x .venv/bin/*` |

---

## Verification Checklist

Before submission, verify:

- [ ] `pytest rag/tests judge/tests -q` → 53 passed
- [ ] `mypy rag/ judge/ --ignore-missing-imports` → clean
- [ ] `black --check rag/ judge/ scripts/` → clean
- [ ] `python rag/scripts/generate_corpus.py` → corpus generated
- [ ] `python rag/evaluation/run_eval.py` → eval_summary.json created
- [ ] `python rag/benchmark/latency.py` → latency_results.json created
- [ ] `python rag/benchmark/cost.py` → cost_comparison.json created
- [ ] `python judge/scripts/run_suite.py ... --mode pointwise` → report.json created
- [ ] `python judge/scripts/run_suite.py ... --mode pairwise` → report.json created
- [ ] `python judge/scripts/bias_experiments.py` → bias_results.json created
- [ ] `python judge/scripts/validate_judge.py` → validation_results.json created
- [ ] `python rag/scripts/aggregate_results.py` → PROBLEM1/2_RESULTS.md created
- [ ] `git status` → clean working tree (only .env.example, .gitignore tracked)

---

## Known Limitations (Documented)

1. Mock providers only — real LLM requires API keys
2. ChromaDB single-node, no replication
3. Cosine similarity only (no hybrid search)
4. Gold labels engineer-curated (not independent human)
6. Chunk page attribution heuristic
7. No API auth / frontend UI
7. Cost estimates are analytical, not quoted

All limitations documented in `SUBMISSION_GUIDE.md`, `rag/README.md`, `judge/README.md`, and result files.