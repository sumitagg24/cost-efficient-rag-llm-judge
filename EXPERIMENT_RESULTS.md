# Experiment Results

Repository: `/mnt/c/Users/Sumit/projects/takehomeassignments`
Date: 2026-11-26

All results below originate from **actual execution** of the pipeline code (or clearly
labeled analytical estimates for the cost comparison). **No metrics are fabricated.**
Deterministic mock-provider results are clearly separated from actual model evaluation;
no real LLM API key was available, so all LLM-involved scores use the mock provider and
are labeled `provider: mock`, `method: heuristic`.

Detailed per-metric breakdowns (formulas, datasets, sample sizes, results, limitations)
are in:
- `rag/results/PROBLEM1_RESULTS.md`
- `rag/results/PROBLEM2_RESULTS.md`

---

## Problem 1 — Cost-Efficient RAG

### Experimental dataset
- File: `rag/eval_data/questions.json`
- Sample size: **20 questions**
- Labels: manually curated relevance labels (question → relevant document(s) + snippet),
  written by hand against the sample corpus; NOT derived from model-generated retrieval.
- Categories: straightforward_factual (13), multi_chunk (2), careful_grounding (2),
  no_answer (2), cross_document (1).

### Retrieval metrics (top_k = 5) — macro-averaged over 20 questions

| Metric | Formula | Result | Sample size | Limitation |
|--------|---------|--------|-------------|------------|
| Recall@K | \|retrieved ∩ relevant\| / \|relevant\| | 0.50 | 20 | Labels engineer-curated, not independent human raters |
| Hit Rate@K | 1 if ≥1 relevant in top-K else 0 | 0.50 | 20 | Labels engineer-curated |
| MRR | 1 / rank(first relevant chunk) | 0.4417 | 20 | Labels engineer-curated |
| nDCG@K | DCG / IDCG (binary relevance) | 0.4597 | 20 | Labels engineer-curated |
| Context Precision | \|retrieved ∩ relevant\| / \|retrieved\| | 0.12 | 20 | Approximate chunk→label matching |

### Answer evaluation (mock / heuristic judge) — 20 questions

| Metric | Result | Sample size | Method |
|--------|--------|-------------|--------|
| Mean faithfulness | 5.0 | 20 | heuristic mock |
| Mean answer relevance | 5.0 | 20 | heuristic mock |
| Mean citation correctness | 5.0 | 20 | heuristic mock |

Limitation: mock judge is a deterministic heuristic, not a real LLM.

### Latency benchmarks

| Metric | Result | Sample size |
|--------|--------|-------------|
| Retrieval p50 | 29.551 ms | 8 queries |
| Retrieval p95 | 104.938 ms | 8 queries |
| Retrieval mean | 43.809 ms | 8 queries |
| Embedding time | 7.12 ms per 1,000 texts | 50 texts |
| Ingestion throughput | 20.3 chunks/sec | 5 files / 11 chunks |

Limitation: single local machine; mock provider is near-instant (no real LLM generation
latency included).

### Cost comparison — analytical estimates (384-dim float32, ~2KB/vector w/ metadata)

| Vectors | Self-hosted ($/mo) | Managed ($/mo) | Cheaper |
|---------|-------------------|----------------|---------|
| 100,000 | 58.42 | 0.14 | managed |
| 1,000,000 | 58.65 | 1.43 | managed |
| 10,000,000 | 60.88 | 14.31 | managed |

Limitation: analytical estimates, not provider quotations; self-hosted = single node,
no replication.

---

## Problem 2 — LLM-as-Judge

### Test suites (Pydantic-validated)
- `judge/test_suite/sample_pointwise.json` — 5 pointwise cases (JSON)
- `judge/test_suite/sample_pointwise.yaml` — 2 pointwise cases (YAML)
- `judge/test_suite/sample_pairwise.json` — 3 pairwise A/B cases (JSON)

### Structured rubric (1–5 scale)
7 criteria, each scored with score + rationale + evidence:
Correctness, Faithfulness/Groundedness, Completeness, Instruction following,
Clarity, Safety, Relevance.

### Pairwise A/B comparison — 3 pairs, both orders evaluated

| Metric | Result | Sample size |
|--------|--------|-------------|
| Win rate A | 0.3333 | 3 |
| Win rate B | 0.0 | 3 |
| Tie rate | 0.6667 | 3 |
| Position flip rate | 0.3333 | 3 |
| Disagreement rate | 0.3333 | 3 |

Position bias mitigation (mandatory): every pair judged A-vs-B and B-vs-A, second
result mapped back to original candidates, flip rate and disagreements reported.

### Bias experiments

| Experiment | Result | Sample size | Finding |
|------------|--------|-------------|---------|
| Verbosity bias — length reward (longer − concise) | 0.0 | 4 variants | Judge does NOT reward length |
| Verbosity bias — verbose-incorrect correctness | 1 | 4 variants | Incorrect verbose answer scored low |
| Sycophancy — style overrides correctness? | False | 4 probes | Style does NOT override correctness |
| Score clustering — clusters excessively? | True | 5 anchors | Dominant bucket share 0.6 ≥ threshold 0.6 |

### Judge validation

| Experiment | Metric | Result | Sample size |
|------------|--------|--------|-------------|
| Gold-label agreement | Agreement rate | 1.0 | 6 curated cases |
| Gold-label agreement | Cohen's kappa | 1.0 | 6 curated cases |
| Test-retest consistency | Agreement rate | 1.0 | 3 cases |
| Test-retest consistency | Disagreement rate | 0.0 | 3 cases |
| Adversarial probes | Failure rate | 0.3333 | 3 probes |

Limitation: mock judge is deterministic, so test-retest agreement is trivially 1.0;
gold labels are engineer-curated (documented, not independent human ratings).

### Auditability & cost

- Audit log: `judge/results/audit.jsonl` — every prompt, raw response, parsed verdict,
  model id, tokens, duration, errors; credentials never logged.
- Token accounting (mock estimates, ~4 chars/token): pointwise ≈1,496 tokens (~$0.0026),
  pairwise ≈1,438 tokens (~$0.0025). Illustrative estimates, not provider quotations.

---

## How to reproduce every experiment

```bash
source .venv/bin/activate

# Problem 1
python rag/scripts/generate_corpus.py
python rag/evaluation/run_eval.py          # rag/results/* (retrieval + answer)
python rag/benchmark/latency.py            # rag/results/latency_results.json
python rag/benchmark/cost.py               # rag/results/cost_comparison.json

# Problem 2
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json --mode pointwise --out judge/results
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json --mode pairwise --out judge/results
python judge/scripts/bias_experiments.py   # judge/results/bias_results.json
python judge/scripts/validate_judge.py     # judge/results/validation_results.json

# Aggregate Markdown reports
python rag/scripts/aggregate_results.py    # rag/results/PROBLEM1_RESULTS.md, PROBLEM2_RESULTS.md

# Tests
pytest rag/tests judge/tests -q            # 29 passed
```
