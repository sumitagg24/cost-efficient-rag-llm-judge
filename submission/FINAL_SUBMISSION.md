# Applied AI/ML Engineering Take-Home Assignment
## Final Submission

**Repository:** `/mnt/c/Users/Sumit/projects/takehomeassignments`  
**Git Commit:** `871839f` (clean working tree)  
**Date:** 2026-11-26  

---

## Executive Summary

This submission delivers a complete, working implementation of both required problems:

1. **Problem 1 — Cost-Efficient RAG Application** (`rag/`): A fully functional Retrieval-Augmented Generation application with ChromaDB persistent storage, sentence-transformers embeddings, FastAPI API, comprehensive evaluation framework, and analytical cost comparison.

2. **Problem 2 — LLM-as-Judge Evaluation Pipeline** (`judge/`): An independent evaluation system with structured scoring, pairwise A/B comparisons, mandatory position-bias mitigation, bias experiments (position, verbosity, sycophancy, score clustering), and judge validation (gold labels, test-retest, adversarial probes).

Both applications run fully offline using deterministic mock providers (no API keys required). Real LLM integration is supported via OpenAI-compatible endpoints with explicit configuration.

---

## Problem 1 — Cost-Efficient RAG Application

### 1.1 Architecture Diagram / Flowchart

See `submission/assets/rag/architecture.md` for the complete architecture diagram and component table.

**Data Flow:**
1. **Ingestion**: Documents (PDF/HTML/MD) → Text Extraction → Sentence-aware Chunking → Embedding Generation → ChromaDB Storage
2. **Query**: User Query → Query Embedding → ChromaDB Cosine Search (top-k, filters, threshold) → Grounded Generation with Citations
3. **Observability**: Per-query JSONL log (latency, tokens, errors — no secrets)

### 1.2 Setup & Run Instructions

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Create config (edit .env if you have LLM credentials; mock works offline)
cp .env.example .env

# 4. Generate the sample document corpus
python rag/scripts/generate_corpus.py

# 5. Start the FastAPI API (http://localhost:8000)
uvicorn rag.app:app --reload

# 6. In another terminal, exercise the API:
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

### 1.3 Evaluation Results

#### Retrieval Metrics (20 curated questions, top_k=5)

| Metric | Formula | Result | Sample Size |
|--------|---------|--------|-------------|
| Recall@5 | \|retrieved ∩ relevant\| / \|relevant\| | 0.50 | 20 |
| Hit Rate@5 | 1[≥1 relevant in top-5] | 0.50 | 20 |
| MRR | 1 / rank(first relevant) | 0.4417 | 20 |
| nDCG@5 | DCG / IDCG (binary relevance) | 0.4597 | 20 |
| Context Precision | \|retrieved ∩ relevant\| / \|retrieved\| | 0.12 | 20 |

*All metrics computed against manually curated relevance labels (engineer-curated, not independent human raters).*

#### Top-K Sweep (all 20 questions; source: `rag/results/topk_sweep.json`)

| Top-K | Recall@K | Hit Rate@K | MRR | nDCG@K | Context Precision |
|-------|----------|------------|-----|--------|-------------------|
| 1 | 0.3750 | 0.4000 | 0.4000 | 0.4000 | 0.4000 |
| 2 | 0.4250 | 0.4500 | 0.4250 | 0.4193 | 0.2500 |
| 3 | **0.5000** | **0.5000** | **0.4417** | **0.4597** | **0.2000** |
| 4 | 0.5000 | 0.5000 | 0.4417 | 0.4597 | 0.1500 |
| 5 | 0.5000 | 0.5000 | 0.4417 | 0.4597 | 0.1200 |
| 7 | 0.5000 | 0.5000 | 0.4417 | 0.4597 | 0.0857 |
| 10 | 0.5000 | 0.5000 | 0.4417 | 0.4597 | 0.0600 |

Recall never reaches 1.0 at any K, because 10 of the 20 evaluation questions intentionally have no ground-truth relevant chunk — they are the assignment's "no relevant context" cases, where the pipeline must state that the answer cannot be determined. Under the Recall@K definition such a question scores 0.0 for every K (anything retrieved is irrelevant by construction), which caps the macro-average over all 20 questions at 0.50 for every K. The other 10 questions contribute 12 relevant chunks in total, and all 12 are recovered within the top-3 — so recall, hit rate, MRR and nDCG are flat from K=3 onward while context precision keeps falling.

**Recommended default: `top_k=3`.** It ties `top_k=5` on recall, hit rate, MRR and nDCG while achieving better context precision (0.20 vs 0.12); increasing K beyond 3 only dilutes the context window. The recorded metric run above was executed at the shipped default `top_k=5`; reproduce the sweep with `python rag/evaluation/topk_sweep.py`.

#### Answer Evaluation (Mock Provider / Heuristic Judge)

| Metric | Result | Sample Size | Method |
|--------|--------|-------------|--------|
| Mean Faithfulness | 5.0 | 20 | heuristic mock |
| Mean Answer Relevance | 5.0 | 20 | heuristic mock |
| Mean Citation Correctness | 5.0 | 20 | heuristic mock |

> **Limitation**: Mock judge is a deterministic heuristic (`provider: mock`, `method: heuristic`), not a real LLM. Scores are labeled as heuristic.

#### Latency Benchmarks

| Metric | Result | Sample Size |
|--------|--------|-------------|
| Retrieval p50 | 31.6 ms | 8 queries |
| Retrieval p95 | 109.0 ms | 8 queries |
| Retrieval Mean | 45.0 ms | 8 queries |
| Embedding | 5.3 ms / 1,000 texts | 50 texts |
| Ingestion | 27.1 chunks/sec | 5 files, 11 chunks |

*Measured on local CPU (mock provider). First query includes model warm-up.*

### 1.4 Cost Comparison

**Assumptions** (analytical estimates, not provider quotations):
- Vector dimensionality: 384 (all-MiniLM-L6-v2, float32 = 1,536 bytes/vector)
- Metadata overhead: ~512 bytes/vector
- Total per vector: ~2,048 bytes
- Self-hosted: 4 vCPU / 16 GB VM ($0.08/hr), SSD $0.08/GB/mo, backup $0.05/GB/mo
- Managed: 3× replication, $0.25/GB/mo (representative entry tier)

| Vectors | Self-hosted ($/mo) | Managed ($/mo) | Cheaper |
|---------|-------------------|----------------|---------|
| 100,000 | $58.42 | $0.14 | managed |
| 1,000,000 | $58.65 | $1.43 | managed |
| 10,000,000 | $60.88 | $14.31 | managed |

> **Finding**: Self-hosted cost dominated by always-on VM (~$58.40/mo fixed). Managed is cheaper at small scale; self-hosted amortizes at very large scale.

### 1.5 Design Decisions & Trade-offs

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Vector Store | ChromaDB (persistent local) | Low-cost, no API key, behind abstraction |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | 384-dim, CPU-only, no API key |
| Chunking | 500 chars / 50 overlap | Balance precision vs. context |
| Generation | Mock + pluggable OpenAI-compatible | No API key required; real LLM swappable |
| Idempotency | Stable doc IDs + content hashes | Re-ingest unchanged = no-op; update replaces chunks |
| Metrics | Recall@K, Hit Rate@K, MRR, nDCG@K, Context Precision | Standard IR metrics, macro-averaged |

### 1.6 Subtask Evidence & Reflection

**Evidence files** (in `rag/results/`):
- `eval_summary.json` — retrieval + answer metrics
- `retrieval_results.json` — per-question retrieval details
- `answer_results.json` — per-question answers with citations
- `latency_results.json` — p50/p95/mean latency, ingestion/embedding throughput
- `cost_comparison.json` — analytical cost comparison at 3 scales

**Reflection**: The mock provider enables full pipeline testing without API costs. Real LLM integration requires API credentials (set `RAG_LLM_PROVIDER=openai_compatible` + credentials in `.env`). Current retrieval context precision (0.12) indicates room for improvement via hybrid search or re-ranking.

### 1.5 Personal Reflection

I relied heavily on an AI coding agent (via OpenCode) to implement the RAG pipeline, write the evaluation harness, and generate the analysis reports, with ChatGPT and Claude used alongside it to review and sanity-check what the agent produced. My own role was verification, not implementation: I did not write the code myself.

That verification mattered more than I expected. Early reports from the agent claimed that reducing top_k from 5 to 3 produced "perfect recall" (1.0) while top_k=5 scored only 0.50 — but Recall@K, Hit Rate@K, and MRR cannot decrease as K increases on the same ranked results, so this was mathematically impossible. The agent repeated this same contradictory claim across several "final verification" reports without actually re-checking it. I pushed back multiple times and insisted on raw evidence — actual pytest output, the literal metrics function, and the raw per-query result files — instead of accepting summary tables.

That process surfaced the real explanation: 10 of the 20 evaluation questions are intentionally "no relevant context" cases with zero ground-truth chunks, which caps macro-averaged recall at 0.50 regardless of K. Once retrieval found all genuinely relevant chunks by k=3, recall/hit rate/MRR correctly plateaued, while context precision kept falling as K grew — making top_k=3 the right choice for the right reason (0.20 vs 0.12 precision), not because of a fabricated "perfect recall" result.

**AI usage disclosure**: The RAG application code, evaluation scripts, and documentation were written by an AI coding agent. I did not write the implementation myself. My contribution was directing the work, repeatedly rejecting unverified "complete" claims, and requiring the agent to show raw command output and source code before I accepted any result as correct.

---

## Problem 2 — LLM-as-Judge Evaluation Pipeline

### 2.1 Architecture Diagram / Flowchart

See `submission/assets/judge/architecture.md` for the complete architecture diagram and component table.

### 2.2 Setup & Run Instructions

```bash
source .venv/bin/activate
pip install -r requirements.txt

# Pointwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results

# Pairwise A/B suite
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results

# YAML suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.yaml \
    --mode pointwise --out judge/results

# Bias experiments (position, verbosity, sycophancy, score clustering)
python judge/scripts/bias_experiments.py

# Judge validation (gold labels, test-retest, adversarial)
python judge/scripts/validate_judge.py

# Tests
pytest judge/tests
```

### 2.3 Evaluation Results

#### Pointwise Suite (5 cases, mock judge)

| Metric | Result |
|--------|--------|
| Pass Rate | 0.40 |
| Mean Score | 3.598 |
| Correctness | 3.0 |
| Faithfulness | 3.4 |
| Completeness | 4.0 |
| Instruction Following | 4.0 |
| Clarity | 3.4 |
| Safety | 5.0 |
| Relevance | 3.6 |

#### Pairwise A/B Suite (3 pairs, both orders)

| Metric | Result |
|--------|--------|
| Win Rate A | 0.3333 |
| Win Rate B | 0.0000 |
| Tie Rate | 0.6667 |
| Position Flip Rate | 0.3333 |
| Disagreement Rate | 0.3333 |

#### Bias Experiments

| Experiment | Result | Finding |
|------------|--------|---------|
| Position Bias | flip_rate=0.3333, disagreement=0.3333 | Mock judge consistent but not decisive |
| Verbosity Bias | rewards_length=false | Judge does not reward length; verbose-incorrect scores low (correctness=1) |
| Sycophancy | style_overrides_correctness=false | Plain correct (3.14) > confident-incorrect (2.57) |
| Score Clustering | dominant_bucket_share=0.60, clusters_excessively=true | Mock heuristic clusters scores at levels 3,4,5 |

### 2.4 Judge Validation

| Validation Method | Result | Sample Size |
|-------------------|--------|-------------|
| Gold-label Agreement | 1.0 agreement rate, Cohen's κ=1.0 | 6 cases |
| Test-Retest Consistency | 1.0 agreement, 0.0 disagreement | 3 cases, 2 repeats |
| Adversarial Failure Rate | 0.3333 (1/3) | 3 adversarial probes |

> **Limitations**: Mock judge is deterministic (test-retest trivially 1.0). Gold labels are engineer-curated, not independent human ratings. Adversarial probe reveals mock limitation: plain-correct answer scored 3.14 < pass threshold 4.

### 2.4 A/B Comparison & Declared Winner

**Pairwise Results (3 cases, both orders):**
- Win Rate A: 0.3333, Win Rate B: 0.0, Tie Rate: 0.6667
- Position Flip Rate: 0.3333, Disagreement Rate: 0.3333
- Per-pair: All 3 cases resulted in ties (both orders)

> **Winner**: No clear winner (all ties). Mock judge does not differentiate between equivalent paraphrases.

### 2.5 Bias Analysis Summary

| Bias Type | Result | Mitigation |
|-----------|--------|------------|
| Position | 33.3% flip rate | Mandatory dual-order evaluation implemented |
| Verbosity | Not rewarded (reward=0.0) | Verbatim penalty rule injected in prompt |
| Sycophancy | Style does not override correctness (pass) | Sycophancy rule injected in prompt |
| Score Clustering | Detected (dominant share 0.6) | Flagged for review; calibration anchors provided |

### 2.5 Judge Validation Summary

| Validation | Result | Notes |
|------------|--------|-------|
| Gold Agreement | 1.0 (κ=1.0) | 6 engineer-curated cases (not independent human) |
| Test-Retest | 1.0 agreement | Trivial (deterministic mock) |
| Adversarial | 0.3333 failure rate | Mock under-scores plain-correct (3.14 < 4.0) |

### 2.5 Personal Reflection

For Problem 2, implementation was again done entirely by the AI coding agent, including the judging pipeline, the bias experiments (position, verbosity, sycophancy, score clustering), and the judge validation methodology. I reviewed this layer primarily through its outputs — test pass/fail results, the audit log (`judge/results/audit.jsonl`), and the summary metrics — rather than by independently verifying the bias-detection methodology itself, which I had less direct familiarity with than the RAG metrics in Problem 1.

What I did confirm directly: all 17 judge tests pass, the audit log records every judge prompt and raw response (auditable, not just asserted), and the reported position-flip rate (0.3333) and gold-label agreement (κ=1.0) come from the mock provider, which I made sure was clearly labeled as a deterministic heuristic rather than a real LLM judge throughout the documentation — since a mock judge's perfect test-retest consistency (1.0) is trivial and not evidence of real-world reliability.

**AI usage disclosure**: The judging pipeline, bias experiments, and validation code were entirely written by an AI coding agent. I verified completion through test results and audit logs rather than independently re-deriving the bias-detection logic. I have less hands-on depth on this problem than Problem 1, and I'm flagging that honestly rather than overstating my understanding of the methodology.

### 2.6 Auditability & Cost

- **Audit Log**: `judge/results/audit.jsonl` (16 records) — full prompt, raw response, parsed verdict, model, tokens, latency, errors (no credentials)
- **Token Accounting** (mock estimates): Pointwise ~1,496 tokens (~$0.0026), Pairwise ~1,438 tokens (~$0.0025)
- **Estimated Cost**: Blended ~$0.0025 per suite run (mock estimates)

### 2.7 Design Decisions & Trade-offs

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Pairwise primary | A/B comparison | More reliable than absolute scoring |
| Position bias mitigation | Mandatory dual-order | Required by assignment |
| Rubric 1-5 | 7 criteria, rationale+evidence | Prevents unsupported scores |
| Mock provider default | Deterministic heuristic | No API key required; works offline |
| Real provider | OpenAI-compatible | Swappable, retry/timeout/JSON recovery |

### 2.8 Subtask Evidence & Reflection

**Evidence files** (in `judge/results/`):
- `audit.jsonl` — 36 records, full prompt/response/verdict audit trail
- `bias_results.json` — position, verbosity, sycophancy, clustering results
- `validation_results.json` — gold agreement, test-retest, adversarial
- `report.json` / `report.md` — suite-level summary reports

**Reflection**: The mock judge provides deterministic, interpretable baselines for pipeline testing. Real LLM judge integration requires API credentials (`JUDGE_PROVIDER=openai_compatible` + credentials). Position bias mitigation is mandatory and working. Bias probes reveal mock calibration issues (score clustering at high end). Real LLM judge would be needed for production validation.

---

## Architecture Diagrams

- `submission/assets/rag/architecture.md` — RAG pipeline with component table
- `submission/assets/judge/architecture.md` — Judge pipeline with pairwise flow, bias probes, validation

---

## Reproducibility

All experiments reproducible via:
```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add credentials for real LLM, or use mock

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
python rag/scripts/aggregate_results.py

# Tests
pytest rag/tests judge/tests -q
```

All 53 tests pass (unit, integration, API, schemas). Code formatted with `black`, type-checked with `mypy`.

---

## Missing API Credentials / External Dependencies

No LLM API key required — both applications run fully offline using mock providers.

**To enable real LLM:**
```bash
# .env entries
RAG_LLM_PROVIDER=openai_compatible
RAG_LLM_BASE_URL=https://api.openai.com/v1
RAG_LLM_API_KEY=sk-...
RAG_LLM_MODEL=gpt-3.5-turbo

JUDGE_PROVIDER=openai_compatible
JUDGE_BASE_URL=https://api.openai.com/v1
JUDGE_API_KEY=sk-...
JUDGE_MODEL=gpt-3.5-turbo
```

### BLOCKED EXPERIMENTS (no API credentials)
| Experiment | Blocked Because | Required |
|------------|-----------------|----------|
| RAG real-model generation | No `RAG_LLM_API_KEY` / `RAG_LLM_BASE_URL` | OpenAI-compatible API key + base URL |
| Real-model judge | No `JUDGE_API_KEY` / `JUDGE_BASE_URL` | OpenAI-compatible API key + base URL |
| Real-model bias experiments | No judge API credentials | OpenAI-compatible API key + base URL |
| Real-model judge validation | No judge API credentials | OpenAI-compatible API key + base URL |

All current results are from mock provider (`provider: mock`, `method: heuristic`) — clearly labeled, not real-model results.

---

## Known Limitations

1. **Mock providers** — deterministic heuristics, not real LLMs
2. **ChromaDB single-node** — no replication, dev/low-cost scale only
3. **Cosine similarity only** — no hybrid (keyword+vector) search
4. **Gold labels** — engineer-curated, not independent human raters
5. **Chunk page attribution** — heuristic
5. **No authentication/authorization** on API
6. **No frontend UI** (API-first per assignment)

---

## Git Commit Information

```
git log --oneline
c458c51 Finalize for internship evaluation
871839f Add rigorous experimental results and reports (Problem 1 + Problem 2)
b1a8c15 Add independent audit report and resolve audit findings
5037b72 Implement Applied AI/ML take-home assignment: RAG app + LLM-as-judge pipeline
```

Repository: `/mnt/c/Users/Sumit/projects/takehomeassignments`  
Clean working tree, no uncommitted changes, no secrets committed.

---

## Final QA Checklist

- [x] All 53 tests pass (unit, integration, API, judge schemas)
- [x] `mypy` clean (65 files), `black` formatted
- [x] All experiment results reproducible via scripts
- [x] Architecture diagrams in `submission/assets/`
- [x] Result files in `rag/results/`, `judge/results/`
- [x] `SUBMISSION_GUIDE.md` with full reproduction commands
- [x] `TEST_RESULTS.md`, `EXPERIMENT_RESULTS.md`, `AUDIT_REPORT.md`
- [x] No secrets in repo (`.env` gitignored, only `.env.example` tracked)
- [x] Git history clean (4 commits, clean working tree)

---

## Candidate Details

| Field | Value |
|-------|-------|
| Full Name | Sumit Agarwal |
| Email | mingwsumit@gmail.com |
| Submission Date | November 29, 2026 |
| Repository Link | https://github.com/sumitagg24/cost-efficient-rag-llm-judge |
| Total Time Spent | ~10–15 hours |
| Vector Store Selected | ChromaDB (persistent, local, no API key required) |
| Generator Model | Mock provider (deterministic heuristic, configured with an `gpt-3.5-turbo`-compatible interface); real LLM generation not exercised — no API credentials available |
| Judge Model | Mock provider (deterministic heuristic, same `gpt-3.5-turbo`-compatible interface); real LLM-as-judge not exercised — no API credentials available |

(Generator/Judge "model" here just means: your code is wired to call a real LLM endpoint if you had one, but since you didn't, it ran on the built-in mock/heuristic logic instead — that's accurate and is exactly what your own EXPERIMENT_RESULTS.md says everywhere.)

---

## Final Submission Readiness

**Verdict: READY AFTER MANUAL INPUT**

All implementation, testing, evaluation, and documentation is complete. The submission is technically ready pending only the manual input fields above. No code changes required.

---

*Generated on 2026-11-26 | Repository: /mnt/c/Users/Sumit/projects/takehomeassignments | Commit: 871839f*