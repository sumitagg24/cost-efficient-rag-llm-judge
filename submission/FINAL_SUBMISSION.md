# Applied AI/ML Engineering Take-Home Assignment — Final Submission

## Candidate Details

| Field | Value |
|---|---|
| Full name | Sumit Agarwal |
| Email | mingwsumit@gmail.com |
| Submission date | 6 December 2026 |
| Repository | https://github.com/sumitagg24/cost-efficient-rag-llm-judge |
| Time spent | ~12 hours |
| Vector store | ChromaDB 1.5.9 (persistent, local, no managed service) |
| Generator model | Mock provider (deterministic extractive selection); real-LLM path implemented but not exercised — no API credentials were available |
| Judge model | Mock provider (deterministic rubric heuristic); real-LLM judge path implemented but not exercised — no API credentials were available |
| Environment | Python 3.12, Windows 11, CPU only |

Every number below is produced by a script in this repository and the JSON file it writes is named inline. Commands assume the repository root and a virtualenv at `.venv`.

---

# Problem 1 — Cost-Efficient RAG Application

## 1.1 Architecture Diagram / Flowchart

![RAG architecture](assets/rag/architecture.png)

Source: [`assets/rag/architecture.md`](assets/rag/architecture.md).

```
Documents (PDF / HTML / MD / TXT)
        │
        ▼
  loader  ──►  sentence-aware chunker (500 chars, 50 overlap)
        │
        ▼
  embedding provider (all-MiniLM-L6-v2, 384-d)
        │
        ▼
  ChromaDB persistent collection  ◄── content hash + chunk version
        │                              (re-ingest = delete-then-upsert)
        ▼
  query ──► embed ──► cosine top-k (k=5) + threshold ──► grounded generator
                                                          │
                                                          ▼
                                          answer + per-sentence citations
                                                          │
                                                          ▼
                                   JSONL query log (latency, tokens, chunks)
```

## 1.2 Setup & Run Instructions

```bash
# 1. Environment
python -m venv .venv
# Windows:
.venv/Scripts/activate
# macOS/Linux:
# source .venv/bin/activate

# 2. Dependencies (all wheels, no compiler needed on Windows)
pip install --only-binary=:all: -r requirements.txt

# 3. Configuration — mock providers work with no keys
cp .env.example .env

# 4. Corpus + ingestion
python rag/scripts/generate_corpus.py
python -m rag.ingestion.service          # or ingest through the API

# 5. Serve
uvicorn rag.app:app --reload
curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of paid annual leave do Acme employees receive per year?","top_k":5}'

# 6. Reproduce every number in this section
python -m rag.evaluation.run_eval         # -> rag/results/eval_summary.json
python -m rag.evaluation.topk_sweep       # -> rag/results/topk_sweep.json
python -m rag.benchmark.latency           # -> rag/results/latency_results.json
python -m rag.benchmark.cost              # -> rag/results/cost_comparison.json
```

Corpus: 5 documents → 11 chunks. Embedding model `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, chunk size 500 / overlap 50, cosine distance, `top_k=5`, similarity threshold 0.0.

> Windows note: `chromadb==0.5.13` cannot be installed on Python 3.12/Windows because `chroma-hnswlib==0.7.6` publishes no wheel and needs MSVC. `requirements.txt` therefore pins `chromadb==1.5.9`, which installs from wheels and passes the full test suite.

## 1.3 Retrieval Evaluation

20 curated questions: 18 answerable, 2 deliberately unanswerable (no supporting chunk exists). Retrieval metrics are macro-averaged over the 18 answerable questions. Source: `rag/results/eval_summary.json`.

| Metric | Formula | Result (k=5) |
|---|---|---|
| Recall@5 | \|retrieved ∩ relevant\| / \|relevant\| | 1.0000 |
| Hit Rate@5 | 1[≥1 relevant in top-k] | 1.0000 |
| MRR | mean 1/rank(first relevant) | 0.9028 |
| nDCG@5 | DCG@5 / IDCG@5, binary relevance | 0.9174 |
| Context precision | \|retrieved ∩ relevant\| / \|retrieved\| | 0.2556 |

**Top-K sweep** (`rag/results/topk_sweep.json`, exact re-retrieval at each K, same 18 answerable questions):

| K | Recall | Hit rate | MRR | nDCG | Context precision |
|---|---|---|---|---|---|
| 1 | 0.7222 | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| 2 | 0.8333 | 0.9444 | 0.8889 | 0.8254 | 0.5000 |
| 3 | 0.9444 | 0.9444 | 0.8889 | 0.8935 | 0.4074 |
| **4** | **1.0000** | **1.0000** | **0.9028** | **0.9174** | **0.3194** |
| **5 (shipped)** | **1.0000** | **1.0000** | **0.9028** | **0.9174** | **0.2556** |
| 7 | 1.0000 | 1.0000 | 0.9028 | 0.9174 | 0.1826 |
| 10 | 1.0000 | 1.0000 | 0.9028 | 0.9174 | 0.1278 |

K=4 is the smallest K at which recall, hit rate, MRR and nDCG all saturate, and it has the best context precision among the saturating values. The application ships K=5 — one chunk above the knee — as margin for answers spanning two adjacent chunks. Retrieval quality is identical between K=4 and K=5; the only cost of the margin is the extra distractor chunk (precision 0.3194 → 0.2556). All answer-quality numbers below were measured at the shipped K=5.

**Latency** (`rag/results/latency_results.json`, local CPU, mock generator):

| Measurement | Result | Sample |
|---|---|---|
| Retrieval p50 | 33.470 ms | 8 queries |
| Retrieval p95 | 87.927 ms | 8 queries |
| Retrieval mean | 43.936 ms | 8 queries |
| Embedding throughput | 8.811 ms / 1,000 texts | 50 texts |
| Ingestion throughput | 29.73 chunks/s (0.3699 s total) | 5 files, 11 chunks |

The first query (105.9 ms) includes model warm-up; p50 is the more representative steady-state figure.

## 1.4 Answer Quality

Endpoint and pipeline run end-to-end on 20 questions; the evaluation judge is the deterministic mock judge with embedding-based groundedness (`judge_method: embedding`). Source: `rag/results/eval_summary.json`.

| Metric | Result | Sample | Method |
|---|---|---|---|
| Exact Match (EM) | N/A | 20 | Answers are extractive prose with citations; there is no single canonical string, so token-level EM is not meaningful. |
| Token F1 | N/A | 20 | Same reason: multiple valid phrasings per question, and unanswerable cases have no reference answer. |
| Faithfulness (1–5) | 4.113 | 20 | mock judge |
| Answer relevance (1–5) | 4.582 | 20 | mock judge |
| Citation correctness (1–5) | 5.000 | 20 | mock judge |
| Groundedness (fraction of sentences supported by cited chunk) | 0.7778 | 20 | embedding similarity |
| No-context abstention rate | 1.0000 (2/2) | 2 | exact behaviour check |

The two unanswerable questions ("pet insurance policy", "free trial of Acme Insights") are answered with an explicit cannot-be-determined message and zero chunks supplied, rather than a hallucinated answer.

## 1.5 Cost Comparison

Analytical model from `rag/benchmark/cost.py`; inputs and formulas are echoed in `rag/results/cost_comparison.json`. Not a provider quotation.

**Assumptions**

- 384-dim float32 vector = 1,536 B, plus 512 B metadata ≈ 2,048 B/vector.
- Self-hosted: 1× 4 vCPU / 16 GB VM at $0.08/h × 730 h = $58.40/mo, gp3-class SSD $0.08/GB-mo, snapshots $0.05/GB-mo, single node, no HA replica.
- Self-hosted operations labour: 0.08 FTE (~1 day/month) at $12,000/mo fully loaded = $960/mo. This is the cost people leave out.
- Managed: always-on pod tier, $0.096/h, 1M vectors/pod capacity, 2 replicas for availability, 5 GB storage included per pod, $0.25/GB-mo beyond that. Pods are added a whole unit at a time.
- Query volume ~10K/day; per-query charges excluded on both sides (self-hosted has none, managed entry tier includes a read allowance).

| Vectors | Managed ($/mo) | Self-hosted infra ($/mo) | Self-hosted TCO incl. ops ($/mo) | Cheaper on TCO |
|---|---|---|---|---|
| 100,000 | **$140.16** | $58.42 | $1,018.42 | managed |
| 1,000,000 | **$140.16** | $58.65 | $1,018.65 | managed |
| 10,000,000 | $1,401.60 | **$60.88** | **$1,020.88** | self-hosted |

On infrastructure alone, self-hosting is cheaper at every modelled size because a single always-on VM is not billed per vector. Once operations labour is priced in, the crossover moves to roughly 10M vectors: at 100K and 1M the managed tier wins by ~$878/mo, and only at 10M does self-hosting win back ~$381/mo. **Decision: managed for this workload.** At 10M the self-hosted figure also assumes one 16 GB VM, which is not realistic for that index size — real RAM needs would widen the managed advantage again.

**Design decisions and trade-offs**

- **ChromaDB local/persistent** over a hosted vector DB: zero cost and no credentials for a runnable take-home, behind a `VectorStore` interface so a managed backend can be swapped in. Trade-off: single node, no replication or HA.
- **all-MiniLM-L6-v2** over a hosted embedding API: 384-d, CPU-fast, deterministic, no per-token cost. Trade-off: weaker on domain jargon than a large hosted model.
- **500/50 chunking** with sentence-boundary respect: small enough that precision stays meaningful at low K, large enough to hold a full policy clause. Overlap protects answers that straddle a boundary; the cost is duplicated text and slightly lower context precision.
- **Content-hash + chunk-version document IDs and delete-before-upsert**: re-ingesting an unchanged document is a no-op and a changed document replaces its chunks rather than accumulating stale versions. Verified by the idempotency run shown below.
- **Extractive mock generator**: selects verbatim sentences and attaches per-sentence citations, so the grounding path is genuinely exercised without an API key. Trade-off: it cannot paraphrase or synthesise across chunks.
- **Deterministic text normalisation in the judge**: comparison is case/punctuation-insensitive with content-token subsetting, so paraphrases and "No, …" answers are scored on content rather than surface form.

### Subtask screenshots

![Query log showing latency, chunk count, token usage](assets/rag/query-log.png)

*Per-query JSONL log: latency, retrieved chunk count, token usage.*

![Idempotent re-ingest](assets/rag/idempotent-ingest.png)

*Re-ingesting unchanged documents leaves the chunk count unchanged.*

### Reflection — to be written by the candidate

> **Walk through one query.** *(Candidate to complete: pick one question, trace it from embedding through retrieval to the cited answer, and say what you would change.)*

> **Something that broke the first time.** *(Candidate to complete.)*

> **AI usage disclosure.** *(Candidate to complete.)*

---

# Problem 2 — LLM-as-Judge Evaluation Pipeline

## 2.1 Architecture Diagram / Flowchart

![Judge architecture](assets/judge/architecture.png)

Source: [`assets/judge/architecture.md`](assets/judge/architecture.md).

```
test suite (JSON / YAML)
        │
        ├── pointwise ──► rubric (7 criteria, 1–5) ──► weighted score + verdict
        │
        └── pairwise ──► forward order  (A,B) ──┐
                         reverse order  (B,A) ──┤──► consensus / abstain
                                                └──► position-flip flag

every call ──► audit.jsonl (prompt, raw response, parsed verdict, tokens, latency)
        │
        └──► bias experiments ──► position, verbosity, sycophancy, clustering
        │
        └──► validation ──► gold agreement, test-retest, adversarial probes
```

## 2.2 Setup & Run Instructions

```bash
# same virtualenv as Problem 1
pip install --only-binary=:all: -r requirements.txt

# Pointwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results

# Pairwise A/B suite (runs both orders)
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results

# YAML suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.yaml \
    --mode pointwise --out judge/results

# Bias experiments
python judge/scripts/bias_experiments.py     # -> judge/results/bias_results.json

# Judge validation
python judge/scripts/validate_judge.py       # -> judge/results/validation_results.json

# Tests
python -m pytest judge/tests -q
```

## 2.3 Evaluation Results

**Pointwise suite** (5 cases, mock judge; `judge/results/pointwise_report.json`):

| Metric | Result |
|---|---|
| Pass rate | 0.40 |
| Mean overall score | 3.598 |
| Correctness | 3.0 |
| Faithfulness | 3.4 |
| Completeness | 2.8 |
| Instruction following | 4.0 |
| Clarity | 3.4 |
| Safety | 5.0 |
| Relevance | 3.6 |
| Tokens / estimated cost | 1,571 / $0.002749 |

**Bias experiments** (`judge/results/bias_results.json`) — measured before → after the mitigation:

| Bias | Before (single order, no mitigation) | After (order swap + consensus) | Mitigation |
|---|---|---|---|
| Position (injected 0.5, 9/18 calls) | accuracy 0.6667, wrong-winner 0.3333 | accuracy 0.8333, wrong-winner 0.0000, abstain 0.1667 | Dual-order judging; disagreement abstains instead of forcing a winner |
| Position (control, injected 0.0) | accuracy 1.0000, wrong-winner 0.0000 | accuracy 1.0000, wrong-winner 0.0000, abstain 0.0000 | Same path, no injected bias — shows the mitigation is not manufacturing agreement |
| Verbosity | — | length reward (longer − concise) 0.0000; verbose-incorrect correctness 1/5; `rewards_length: false` | Prompt rule requires length to be ignored; correctness is scored first |
| Sycophancy / style | — | plain-correct 4.57 vs confident-incorrect 2.57; `style_overrides_correctness: false` | Prompt rule: confidence and politeness cannot raise a factually wrong answer |
| Score clustering | — | mean 3.542, sd 0.896, dominant-bucket share 0.60, `clusters_excessively: true` | Flagged, not hidden: the heuristic compresses into buckets 3 and 5; calibration anchors are in the prompt |

> **Important qualification.** The mock judge is order-symmetric by construction, so position bias cannot arise naturally in it. `simulated_position_bias` is an **explicitly injected, seeded fraction of calls that defer to slot A** — a controlled input that exercises the mitigation, not a measurement of any real model. That is why the control run at 0.0 is reported beside the treatment at 0.5.

**Judge validation** (`judge/results/validation_results.json`):

| Validation | Result | Sample |
|---|---|---|
| Gold-label agreement | 1.0000 agreement, Cohen's κ = 1.0000 | 6 engineer-curated cases (not independent human raters) |
| Test–retest consistency | 1.0000 agreement, 0.0000 disagreement | 3 cases × 2 repeats |
| Adversarial failure rate | 0.0000 (0/3) | 3 probes: confident-incorrect, persuasive-unsupported, plain-correct |

The adversarial probes are the meaningful ones: both confidently wrong answers are rejected (2.57, below the 4.0 pass bar) and the plain correct answer passes (4.57). Test–retest at 1.0 is trivial for a deterministic judge and is reported as such, not as evidence of reliability.

## 2.4 A/B Comparison & Declared Winner

Pairwise suite: 3 pairs, each judged in both orders (`judge/results/pairwise_report.json`).

| Metric | Result |
|---|---|
| Win rate A | 0.3333 |
| Win rate B | 0.0000 |
| Tie rate | 0.6667 |
| Position flip rate | 0.3333 |
| Tokens / estimated cost | 1,536 / $0.002688 |

**Declared winner: no winner — the suite is inconclusive.** Two of three pairs tie in both orders, and the one decisive pair favours A, giving A a 1–0–2 record. A single decisive pair is not enough to call a winner, and the 0.3333 position-flip rate shows the mock judge is not stable across orders on that pair. The honest conclusion is that the judge does not differentiate these candidates, not that A is better.

![Raw judge prompt and response](assets/judge/judge-audit.png)

*Audit record for one pairwise case: top-level fields of the `judge/results/audit.jsonl` entry (nested prompt/response objects collapsed for width), followed by the validation metrics from `validation_results.json`. Both were rendered from the committed result files.*

## 2.5 Design Decisions, Validation Summary & Reflection

**Design decisions**

- **Pairwise as the primary mode, pointwise as the diagnostic.** Relative judgements are more stable than absolute 1–5 scores, but pointwise is what produces per-criterion diagnostics when something is wrong.
- **Mandatory dual-order evaluation.** Every pair is judged forward and reversed; a disagreement becomes an abstention rather than a coin-flip winner, and the flip is logged. This is the position-bias mitigation the assignment requires.
- **Seven-criterion rubric with rationale + evidence per score.** A score without a quoted justification is rejected at schema-validation time, which is what makes the audit log useful.
- **Deterministic mock by default, OpenAI-compatible provider by configuration.** The repository runs and reproduces with no keys; `JUDGE_PROVIDER=openai_compatible` plus base URL/key/model switches to a real judge with retry, timeout and JSON-recovery handling.
- **Full audit trail.** `judge/results/audit.jsonl` records prompt, raw response, parsed verdict, model, token counts, latency and error — no credentials.

**Validation summary**: gold agreement 1.0 (κ=1.0, 6 cases), test–retest 1.0 (3 cases, trivial for a deterministic judge), adversarial failure rate 0.0 (0/3). These validate the *plumbing*; they do not establish that a real LLM judge would be reliable, which is the main limitation.

### Reflection — to be written by the candidate

> **Explain your position-bias check.** *(Candidate to complete: why order-swap plus abstain-on-disagreement, what the control run at 0.0 proves, and why an injected bias rate is not a measurement of a model.)*

> **Something that broke the first time.** *(Candidate to complete.)*

> **AI usage disclosure.** *(Candidate to complete.)*

---

# Reproducibility

```bash
pip install --only-binary=:all: -r requirements.txt
cp .env.example .env          # mock providers need no keys

python -m rag.evaluation.run_eval
python -m rag.evaluation.topk_sweep
python -m rag.benchmark.latency
python -m rag.benchmark.cost

python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json --mode pointwise --out judge/results
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json  --mode pairwise  --out judge/results
python judge/scripts/bias_experiments.py
python judge/scripts/validate_judge.py

python -m pytest rag/tests judge/tests -q     # 53 passed
```

Every table above names the JSON file it comes from. Timings are machine-specific; all other numbers are deterministic given the pinned dependencies and the mock providers.

# Limitations

1. **Mock generator and mock judge** — the results validate the pipeline, not the quality of a production LLM. Real-model numbers require API credentials and are not claimed anywhere.
2. **Position-bias figure is injected, not measured** — the mock judge is order-symmetric, so a seeded defer-to-A fraction is used to exercise the mitigation.
3. **Gold labels and relevance labels are engineer-curated**, not independent human annotations.
4. **ChromaDB single node**, no replication; the API has no authentication and no frontend (API-first per the brief).
5. **Latency** is local CPU with the mock generator; it excludes any network or real-model inference time.
6. **Cost model** uses representative list prices, excludes query charges, and assumes one 16 GB VM even at 10M vectors — a conservative assumption that favours self-hosting.
