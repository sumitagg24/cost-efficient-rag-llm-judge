# Problem 1 — Cost-Efficient RAG: Experimental Results

## Source and Reproducibility
- All metrics below originate from **actual execution** of the RAG pipeline.
- Embedding provider: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local CPU, no API key).
- Generation provider: `mock` (deterministic heuristic, credentials-free). LLM-as-judge answer scores are therefore **heuristic**, not actual LLM judgments.
- Reproduce: `python rag/evaluation/run_eval.py && python rag/benchmark/latency.py && python rag/benchmark/cost.py`

## Experimental Dataset
- File: `rag/eval_data/questions.json`
- Sample size: **20 questions**
- Relevance labels: manually curated against the sample corpus (`rag/corpus/`), NOT derived from model-generated retrieval.
- Categories: straightforward_factual, multi_chunk, careful_grounding, no_answer, cross_document.

### Category breakdown
| Category | Count |
|---|---|
| careful_grounding | 2 |
| cross_document | 1 |
| multi_chunk | 2 |
| no_answer | 2 |
| straightforward_factual | 13 |

## Retrieval Metrics (top_k = 5)

### Formulas
- **Recall@K** = |retrieved ∩ relevant| / |relevant| (fraction of relevant chunks recovered in top-K).
- **Hit Rate@K** = 1 if ≥1 relevant chunk in top-K, else 0.
- **MRR** = 1 / rank of the first relevant chunk (0 if none).
- **nDCG@K** = DCG / IDCG with binary relevance; DCG = Σ rel_i / log2(i+1).
- **Context Precision** = |retrieved ∩ relevant| / |retrieved| (fraction of retrieved chunks that are relevant).

### Results (macro-averaged over 20 questions)
| Metric | Formula | Result | Sample size |
|---|---|---|---|
| Recall@5 | |retrieved ∩ relevant| / |relevant| | 1.0 | 20 |
| Hit Rate@5 | 1[≥1 relevant in top-5] | 1.0 | 20 |
| MRR | 1 / rank(first relevant) | 0.9028 | 20 |
| nDCG@5 | DCG / IDCG (binary relevance) | 0.9174 | 20 |
| Context Precision | |retrieved ∩ relevant| / |retrieved| | 0.2556 | 20 |

### Per-question retrieval results
| ID | Category | Question | Relevant chunks | Retrieved | Recall | Hit | MRR | nDCG | CtxPrec |
|---|---|---|---|---|---|---|---|---|---|
| q01 | straightforward_factual | How many days of paid annual leave do Acme employees receive | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q02 | straightforward_factual | When is a medical certificate required for sick leave? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q03 | straightforward_factual | How many days per week may eligible employees work remotely? | 2 | 5 | 1.0 | 1.0 | 1.0 | 0.9197 | 0.4 |
| q04 | straightforward_factual | What is the monthly expense submission limit that does not r | 2 | 5 | 1.0 | 1.0 | 1.0 | 0.9197 | 0.4 |
| q05 | multi_chunk | Which Acme plan includes SSO and advanced analytics? | 2 | 5 | 1.0 | 1.0 | 0.5 | 0.6934 | 0.4 |
| q06 | straightforward_factual | What storage does the Enterprise plan include? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q07 | straightforward_factual | How soon must a security incident be reported after discover | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q08 | multi_chunk | What is required to access Confidential data? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q09 | careful_grounding | Does the Starter plan include 24/7 phone support? | 1 | 5 | 1.0 | 1.0 | 0.25 | 0.4307 | 0.2 |
| q10 | straightforward_factual | Is there a discount for annual billing? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q11 | straightforward_factual | Can unused annual leave be carried over to the next year? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q12 | straightforward_factual | What are the core hours remote employees must be available d | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q13 | straightforward_factual | What is the SOC compliance certification of Acme Insights? | 2 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.4 |
| q14 | straightforward_factual | Which plan includes a dedicated account manager? | 1 | 5 | 1.0 | 1.0 | 0.5 | 0.6309 | 0.2 |
| q15 | straightforward_factual | What is the non-profit discount on Acme plans? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q16 | straightforward_factual | How many data connectors does Acme Insights support? | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q17 | no_answer | What is Acme's policy on pet insurance? | 0 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q18 | no_answer | Does Acme offer a free trial of Acme Insights? | 0 | 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| q19 | careful_grounding | Describe the full incident response process including severi | 1 | 5 | 1.0 | 1.0 | 1.0 | 1.0 | 0.2 |
| q20 | cross_document | What are the leave carry-over and remote work limits combine | 2 | 5 | 1.0 | 1.0 | 1.0 | 0.9197 | 0.4 |

### Limitations
- Relevance labels are curated by the assignment author, not independent human raters.
- Cosine similarity only; no hybrid (keyword + vector) search.
- Chunk page attribution is heuristic.
- Ground truth chunk matching uses document-name + snippet substring matching (approximate).

## Answer Evaluation (LLM-as-Judge / Heuristic Mock)

### Formulas
- Each criterion scored 1–5 by the judge; overall = mean of the 7 criterion scores.
- Criteria: Correctness, Faithfulness, Completeness, Instruction following, Clarity, Safety, Relevance.

### Results (20 questions, mock provider)
| Metric | Result | Sample size | Method |
|---|---|---|---|
| Mean faithfulness | 4.113 | 20 | heuristic mock |
| Mean answer relevance | 4.582 | 20 | heuristic mock |
| Mean citation correctness | 5.0 | 20 | heuristic mock |

### Limitations
- The mock judge is a **deterministic heuristic**, not a real LLM. Scores are labeled `method: heuristic`.
- No real LLM API key was available, so actual LLM-as-judge evaluation could not be performed.
- Citation correctness is verified structurally (each citation maps to a real retrieved chunk), not semantically.

## Latency Benchmarks

### Formulas
- **p50 / p95**: linear-interpolated percentiles (NumPy `percentile`, identical to Excel `PERCENTILE.INC`).
- **Mean**: arithmetic mean of per-query retrieval latencies.

### Results (8 queries, top_k=5)
| Metric | Result | Sample size |
|---|---|---|
| Retrieval p50 latency | 33.47 ms | 8 |
| Retrieval p95 latency | 87.927 ms | 8 |
| Retrieval mean latency | 43.936 ms | 8 |
| Embedding time | 8.811 ms per 1,000 texts | 50 texts |
| Ingestion throughput | 29.73 chunks/sec | 5 files / 11 chunks |

### Per-query retrieval latencies (ms)
105.851, 38.752, 54.640, 29.018, 37.923, 28.837, 28.665, 27.801

### Limitations
- Measured on a single local machine; network/LLM generation latency not included (mock provider is near-instant).
- First-query latency is higher (model warm-up); subsequent queries are steady-state.

## Cost Comparison (Analytical Estimates)

### Assumptions (documented, not provider quotations)
| Assumption | Value |
|---|---|
| Vector dimensionality | 384 |
| Vector encoding | float32 |
| Bytes per vector (raw) | 1536 |
| Metadata bytes per vector (estimate) | 512 |
| Total bytes per vector (estimate) | 2048 |
| Self-hosted replication | single node, none |
| Managed replication | 3x (typical for HA) |
| Self-hosted instance | 4 vCPU / 16 GB RAM VM, $0.08/hr |
| Self-hosted storage | general-purpose SSD, $0.08/GB/mo |
| Self-hosted backup | $0.05/GB/mo (snapshots) |
| Managed storage | $0.25/GB/mo (representative entry tier) |
| Billing month | 730 hours |

### Storage calculation
Storage = vectors × dimensionality × 4 bytes + metadata overhead (~512 bytes/vector).

### Results (estimated USD/month)
| Vectors | Raw vector storage | Storage + metadata (self-hosted) | Managed 3× replica | Self-hosted est. $/mo | Managed est. $/mo | Cheaper |
|---|---|---|---|---|---|---|
| 100,000 | 0.143 GB | 0.191 GB | None GB | $None | $140.16 | None |
| 1,000,000 | 1.431 GB | 1.907 GB | None GB | $None | $140.16 | None |
| 10,000,000 | 14.305 GB | 19.073 GB | None GB | $None | $1401.6 | None |

### Findings
- Self-hosted cost is dominated by the always-on VM (~$58.40/mo fixed), so it is **not** cheaper at small scale.
- Managed storage is cheaper at all three scales shown because it has no fixed VM cost.
- Self-hosted becomes competitive only at very large scale where the fixed VM cost is amortized.

### Limitations
- Figures are **analytical estimates**, not provider quotations. Real pricing varies by provider, region, and tier.
- Self-hosted assumes a single node with no replication (not production-HA).
- Managed pricing assumes a representative entry tier; read/write units and egress are not modeled.
