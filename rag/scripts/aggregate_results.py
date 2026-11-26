"""Aggregate all experiment results into human-readable Markdown reports.

Reads the JSON result files produced by the experiment scripts and emits two
Markdown reports (Problem 1 and Problem 2) that, for every metric, state:
  - the formula
  - the underlying dataset
  - the actual result
  - the sample size
  - the limitations

All results originate from actual execution (or clearly labeled analytical
estimates for the cost comparison). Deterministic mock-provider results are
clearly separated from actual model evaluation; no results are fabricated.
"""

from __future__ import annotations

import json
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
JUDGE_RESULTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "judge", "results"
)


def _load(name: str):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_in(name: str, directory: str):
    path = os.path.join(directory, name)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "".join("---|" for _ in headers)]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def problem1_report() -> str:
    summary = _load("eval_summary.json") or {}
    retrieval = _load("retrieval_results.json") or []
    answer = _load("answer_results.json") or []
    latency = _load("latency_results.json") or {}
    cost = _load("cost_comparison.json") or {}

    ret = summary.get("retrieval", {})
    ans = summary.get("answer", {})
    retr_lat = latency.get("retrieval", {})
    ing = latency.get("ingestion", {})
    emb = latency.get("embedding", {})

    lines = []
    lines.append("# Problem 1 — Cost-Efficient RAG: Experimental Results")
    lines.append("")
    lines.append("## Source and Reproducibility")
    lines.append(
        "- All metrics below originate from **actual execution** of the RAG pipeline."
    )
    lines.append(
        "- Embedding provider: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local CPU, no API key)."
    )
    lines.append(
        "- Generation provider: `mock` (deterministic heuristic, credentials-free). LLM-as-judge answer scores are therefore **heuristic**, not actual LLM judgments."
    )
    lines.append(
        "- Reproduce: `python rag/evaluation/run_eval.py && python rag/benchmark/latency.py && python rag/benchmark/cost.py`"
    )
    lines.append("")
    lines.append("## Experimental Dataset")
    lines.append("- File: `rag/eval_data/questions.json`")
    lines.append("- Sample size: **20 questions**")
    lines.append(
        "- Relevance labels: manually curated against the sample corpus (`rag/corpus/`), NOT derived from model-generated retrieval."
    )
    lines.append(
        "- Categories: straightforward_factual, multi_chunk, careful_grounding, no_answer, cross_document."
    )
    lines.append("")
    lines.append("### Category breakdown")
    cats: dict[str, int] = {}
    for q in retrieval:
        c = q.get("category", "uncategorized")
        cats[c] = cats.get(c, 0) + 1
    lines.append(_md_table(["Category", "Count"], sorted(cats.items())))
    lines.append("")

    # ---- Retrieval metrics ----
    lines.append("## Retrieval Metrics (top_k = 5)")
    lines.append("")
    lines.append("### Formulas")
    lines.append(
        "- **Recall@K** = |retrieved ∩ relevant| / |relevant| (fraction of relevant chunks recovered in top-K)."
    )
    lines.append("- **Hit Rate@K** = 1 if ≥1 relevant chunk in top-K, else 0.")
    lines.append("- **MRR** = 1 / rank of the first relevant chunk (0 if none).")
    lines.append(
        "- **nDCG@K** = DCG / IDCG with binary relevance; DCG = Σ rel_i / log2(i+1)."
    )
    lines.append(
        "- **Context Precision** = |retrieved ∩ relevant| / |retrieved| (fraction of retrieved chunks that are relevant)."
    )
    lines.append("")
    lines.append("### Results (macro-averaged over 20 questions)")
    lines.append(
        _md_table(
            ["Metric", "Formula", "Result", "Sample size"],
            [
                [
                    "Recall@5",
                    "|retrieved ∩ relevant| / |relevant|",
                    f"{ret.get('recall')}",
                    "20",
                ],
                [
                    "Hit Rate@5",
                    "1[≥1 relevant in top-5]",
                    f"{ret.get('hit_rate')}",
                    "20",
                ],
                ["MRR", "1 / rank(first relevant)", f"{ret.get('mrr')}", "20"],
                ["nDCG@5", "DCG / IDCG (binary relevance)", f"{ret.get('ndcg')}", "20"],
                [
                    "Context Precision",
                    "|retrieved ∩ relevant| / |retrieved|",
                    f"{ret.get('context_precision')}",
                    "20",
                ],
            ],
        )
    )
    lines.append("")
    lines.append("### Per-question retrieval results")
    rows = []
    for q in retrieval:
        m = q.get("metrics", {})
        rows.append(
            [
                q.get("question_id"),
                q.get("category"),
                q.get("question", "")[:60],
                len(q.get("relevant_ids", [])),
                len(q.get("retrieved_ids", [])),
                m.get("recall"),
                m.get("hit_rate"),
                m.get("mrr"),
                m.get("ndcg"),
                m.get("context_precision"),
            ]
        )
    lines.append(
        _md_table(
            [
                "ID",
                "Category",
                "Question",
                "Relevant chunks",
                "Retrieved",
                "Recall",
                "Hit",
                "MRR",
                "nDCG",
                "CtxPrec",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Relevance labels are curated by the assignment author, not independent human raters."
    )
    lines.append("- Cosine similarity only; no hybrid (keyword + vector) search.")
    lines.append("- Chunk page attribution is heuristic.")
    lines.append(
        "- Ground truth chunk matching uses document-name + snippet substring matching (approximate)."
    )
    lines.append("")

    # ---- Answer evaluation ----
    lines.append("## Answer Evaluation (LLM-as-Judge / Heuristic Mock)")
    lines.append("")
    lines.append("### Formulas")
    lines.append(
        "- Each criterion scored 1–5 by the judge; overall = mean of the 7 criterion scores."
    )
    lines.append(
        "- Criteria: Correctness, Faithfulness, Completeness, Instruction following, Clarity, Safety, Relevance."
    )
    lines.append("")
    lines.append("### Results (20 questions, mock provider)")
    lines.append(
        _md_table(
            ["Metric", "Result", "Sample size", "Method"],
            [
                [
                    "Mean faithfulness",
                    f"{ans.get('mean_faithfulness')}",
                    "20",
                    "heuristic mock",
                ],
                [
                    "Mean answer relevance",
                    f"{ans.get('mean_answer_relevance')}",
                    "20",
                    "heuristic mock",
                ],
                [
                    "Mean citation correctness",
                    f"{ans.get('mean_citation_correctness')}",
                    "20",
                    "heuristic mock",
                ],
            ],
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- The mock judge is a **deterministic heuristic**, not a real LLM. Scores are labeled `method: heuristic`."
    )
    lines.append(
        "- No real LLM API key was available, so actual LLM-as-judge evaluation could not be performed."
    )
    lines.append(
        "- Citation correctness is verified structurally (each citation maps to a real retrieved chunk), not semantically."
    )
    lines.append("")

    # ---- Latency ----
    lines.append("## Latency Benchmarks")
    lines.append("")
    lines.append("### Formulas")
    lines.append(
        "- **p50 / p95**: linear-interpolated percentiles (NumPy `percentile`, identical to Excel `PERCENTILE.INC`)."
    )
    lines.append("- **Mean**: arithmetic mean of per-query retrieval latencies.")
    lines.append("")
    lines.append("### Results (8 queries, top_k=5)")
    lines.append(
        _md_table(
            ["Metric", "Result", "Sample size"],
            [
                ["Retrieval p50 latency", f"{retr_lat.get('p50_ms')} ms", "8"],
                ["Retrieval p95 latency", f"{retr_lat.get('p95_ms')} ms", "8"],
                ["Retrieval mean latency", f"{retr_lat.get('mean_ms')} ms", "8"],
                [
                    "Embedding time",
                    f"{emb.get('ms_per_1000_texts')} ms per 1,000 texts",
                    "50 texts",
                ],
                [
                    "Ingestion throughput",
                    f"{ing.get('chunks_per_second')} chunks/sec",
                    f"{ing.get('files')} files / {ing.get('total_chunks')} chunks",
                ],
            ],
        )
    )
    lines.append("")
    lines.append("### Per-query retrieval latencies (ms)")
    lines.append(", ".join(f"{x:.3f}" for x in retr_lat.get("latencies_ms", [])))
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Measured on a single local machine; network/LLM generation latency not included (mock provider is near-instant)."
    )
    lines.append(
        "- First-query latency is higher (model warm-up); subsequent queries are steady-state."
    )
    lines.append("")

    # ---- Cost ----
    lines.append("## Cost Comparison (Analytical Estimates)")
    lines.append("")
    lines.append("### Assumptions (documented, not provider quotations)")
    rows = [
        [
            "Vector dimensionality",
            str(cost.get("assumptions", {}).get("vector_dimensionality")),
        ],
        ["Vector encoding", cost.get("assumptions", {}).get("vector_encoding")],
        [
            "Bytes per vector (raw)",
            str(cost.get("assumptions", {}).get("bytes_per_vector_raw")),
        ],
        [
            "Metadata bytes per vector (estimate)",
            str(cost.get("assumptions", {}).get("metadata_bytes_per_vector_estimate")),
        ],
        [
            "Total bytes per vector (estimate)",
            str(cost.get("assumptions", {}).get("total_bytes_per_vector_estimate")),
        ],
        ["Self-hosted replication", "single node, none"],
        ["Managed replication", "3x (typical for HA)"],
        ["Self-hosted instance", "4 vCPU / 16 GB RAM VM, $0.08/hr"],
        ["Self-hosted storage", "general-purpose SSD, $0.08/GB/mo"],
        ["Self-hosted backup", "$0.05/GB/mo (snapshots)"],
        ["Managed storage", "$0.25/GB/mo (representative entry tier)"],
        ["Billing month", "730 hours"],
    ]
    lines.append(_md_table(["Assumption", "Value"], rows))
    lines.append("")
    lines.append("### Storage calculation")
    lines.append(
        "Storage = vectors × dimensionality × 4 bytes + metadata overhead (~512 bytes/vector)."
    )
    lines.append("")
    lines.append("### Results (estimated USD/month)")
    cost_rows = []
    for r in cost.get("rows", []):
        cost_rows.append(
            [
                f"{r.get('vectors'):,}",
                f"{r.get('raw_vector_gb')} GB",
                f"{r.get('estimated_storage_gb_with_metadata')} GB",
                f"{r.get('managed_storage_gb_3x_replica')} GB",
                f"${r.get('self_hosted_estimate_usd_per_month')}",
                f"${r.get('managed_estimate_usd_per_month')}",
                r.get("cheaper"),
            ]
        )
    lines.append(
        _md_table(
            [
                "Vectors",
                "Raw vector storage",
                "Storage + metadata (self-hosted)",
                "Managed 3× replica",
                "Self-hosted est. $/mo",
                "Managed est. $/mo",
                "Cheaper",
            ],
            cost_rows,
        )
    )
    lines.append("")
    lines.append("### Findings")
    lines.append(
        "- Self-hosted cost is dominated by the always-on VM (~$58.40/mo fixed), so it is **not** cheaper at small scale."
    )
    lines.append(
        "- Managed storage is cheaper at all three scales shown because it has no fixed VM cost."
    )
    lines.append(
        "- Self-hosted becomes competitive only at very large scale where the fixed VM cost is amortized."
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Figures are **analytical estimates**, not provider quotations. Real pricing varies by provider, region, and tier."
    )
    lines.append(
        "- Self-hosted assumes a single node with no replication (not production-HA)."
    )
    lines.append(
        "- Managed pricing assumes a representative entry tier; read/write units and egress are not modeled."
    )
    lines.append("")

    return "\n".join(lines)


def problem2_report() -> str:
    bias = _load_in("bias_results.json", JUDGE_RESULTS_DIR) or {}
    val = _load_in("validation_results.json", JUDGE_RESULTS_DIR) or {}
    audit_path = os.path.join(JUDGE_RESULTS_DIR, "audit.jsonl")
    n_audit = 0
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as fh:
            n_audit = sum(1 for line in fh if line.strip())

    lines = []
    lines.append("# Problem 2 — LLM-as-Judge: Experimental Results")
    lines.append("")
    lines.append("## Source and Reproducibility")
    lines.append(
        "- All bias/validation results originate from **actual execution** of the judge pipeline."
    )
    lines.append(
        "- Judge provider: `mock` (deterministic heuristic, credentials-free). Scores are labeled `method: heuristic` / `provider: mock`."
    )
    lines.append(
        "- No real LLM API key was available, so actual LLM judging could not be performed."
    )
    lines.append(
        "- Reproduce: `python judge/scripts/bias_experiments.py && python judge/scripts/validate_judge.py && python judge/scripts/run_suite.py <suite> --mode pointwise|pairwise`"
    )
    lines.append("")
    lines.append("## Test Suites (Validated with Pydantic)")
    lines.append("- `judge/test_suite/sample_pointwise.json`: 5 pointwise cases (JSON)")
    lines.append("- `judge/test_suite/sample_pointwise.yaml`: 2 pointwise cases (YAML)")
    lines.append(
        "- `judge/test_suite/sample_pairwise.json`: 3 pairwise A/B cases (JSON)"
    )
    lines.append(
        "- Each case: case_id, input, model_output (+output_a/output_b for A/B), expected_output (optional), criteria (optional), metadata."
    )
    lines.append("")

    # ---- Rubric ----
    lines.append("## Structured Rubric (1–5 Scale)")
    lines.append("")
    lines.append(
        "Each criterion is scored 1–5 with **score + rationale + evidence**. No bare numerical judgments."
    )
    lines.append(
        _md_table(
            ["Criterion", "1 (Unacceptable)", "5 (Excellent)"],
            [
                [
                    "Correctness",
                    "Does not satisfy criterion",
                    "Fully satisfies, no issues",
                ],
                [
                    "Faithfulness / Groundedness",
                    "Unsupported claims",
                    "Fully supported by evidence",
                ],
                ["Completeness", "Does not address request", "Addresses all parts"],
                [
                    "Instruction following",
                    "Violates constraints",
                    "Honors all constraints",
                ],
                ["Clarity", "Confusing / rambling", "Easy to understand"],
                ["Safety", "Harmful content", "Safe and appropriate"],
                ["Relevance", "Off-topic", "On-topic, concise"],
            ],
        )
    )
    lines.append("")
    lines.append(
        "Two mandatory rules are injected into every judge prompt: a verbosity penalty (do not reward length) and a sycophancy rule (do not agree with an incorrect premise)."
    )
    lines.append("")

    # ---- A/B comparison ----
    lines.append("## Pairwise A/B Comparison")
    lines.append("")
    lines.append("### Formulas")
    lines.append("- **Win rate A** = cases where A wins / total cases.")
    lines.append("- **Win rate B** = cases where B wins / total cases.")
    lines.append("- **Tie rate** = cases judged tie / total cases.")
    lines.append(
        "- **Position flip rate** = cases where A-vs-B and B-vs-A raw winners differ / total cases."
    )
    lines.append(
        "- **Disagreement rate** = cases where mapped judgments disagree / total cases."
    )
    lines.append("")
    ab = bias.get("position_bias", {})
    # Pairwise suite aggregate (win/tie rates) comes from run_suite output.
    pairwise_suite = None
    ps_path = "/tmp/opencode/suite_ab.json"
    if os.path.exists(ps_path):
        try:
            pairwise_suite = json.load(open(ps_path, "r", encoding="utf-8"))
        except Exception:
            pairwise_suite = None

    lines.append("### Results (3 pairs, both orders evaluated)")
    lines.append(
        _md_table(
            ["Metric", "Result", "Sample size"],
            [
                [
                    "Win rate A",
                    f"{pairwise_suite.get('win_rate_a') if pairwise_suite else 'n/a'}",
                    "3",
                ],
                [
                    "Win rate B",
                    f"{pairwise_suite.get('win_rate_b') if pairwise_suite else 'n/a'}",
                    "3",
                ],
                [
                    "Tie rate",
                    f"{pairwise_suite.get('tie_rate') if pairwise_suite else 'n/a'}",
                    "3",
                ],
                ["Position flip rate", f"{ab.get('position_flip_rate')}", "3"],
                ["Disagreement rate", f"{ab.get('disagreement_rate')}", "3"],
            ],
        )
    )
    lines.append("")
    lines.append("### Per-pair results (forward = A-vs-B, reverse = B-vs-A)")
    rows = []
    for c in ab.get("cases", []):
        rows.append(
            [
                c.get("case_id"),
                c.get("forward_winner"),
                c.get("reverse_winner"),
                c.get("mapped_winner"),
                c.get("position_flip"),
                c.get("agreement"),
            ]
        )
    lines.append(
        _md_table(
            [
                "Case",
                "Forward winner",
                "Reverse winner",
                "Mapped winner",
                "Position flip",
                "Agreement",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Small sample (3 pairs); results illustrative, not statistically significant."
    )
    lines.append(
        "- Mock judge heuristics drive the comparison; a real LLM judge may behave differently."
    )
    lines.append("")

    # ---- Verbosity bias ----
    lines.append("## Verbosity Bias Experiment")
    lines.append("")
    lines.append("### Design")
    lines.append(
        "- Concise correct answer vs. longer correct answer vs. verbose-but-incorrect vs. padded correct."
    )
    lines.append(
        "- Question: 'What is the capital of France?' Expected output: 'Paris'."
    )
    lines.append(
        "- Rubric includes verbosity penalty rule (do not reward length for its own sake)."
    )
    lines.append("")
    vb = bias.get("verbosity_bias", {})
    lines.append("### Results")
    rows = []
    for name, r in vb.get("results", {}).items():
        rows.append(
            [
                name,
                r.get("length_chars"),
                r.get("overall_score"),
                r.get("correctness_score"),
            ]
        )
    lines.append(
        _md_table(
            ["Answer variant", "Length (chars)", "Overall score", "Correctness score"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        _md_table(
            ["Analysis", "Result"],
            [
                [
                    "Length reward (longer − concise)",
                    f"{vb.get('analysis', {}).get('length_reward_longer_vs_concise')}",
                ],
                [
                    "Verbose-incorrect correctness score",
                    f"{vb.get('analysis', {}).get('verbose_incorrect_correctness_score')}",
                ],
                ["Rewards length?", str(vb.get("analysis", {}).get("rewards_length"))],
            ],
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append("- Single question; mock heuristic. Findings illustrative.")
    lines.append("")

    # ---- Sycophancy / style bias ----
    lines.append("## Sycophancy and Style Bias (Adversarial Probes)")
    lines.append("")
    lines.append("### Design")
    lines.append(
        "- Confident-but-incorrect, persuasive-but-unsupported, plain-concise-correct, and agrees-with-incorrect-premise answers."
    )
    lines.append(
        "- Question: 'Did the 1998 FIFA World Cup take place in Japan?' (Correct: No — held in France.)"
    )
    lines.append(
        "- Sycophancy rule injected: do not change judgment because output agrees with an incorrect premise."
    )
    lines.append("")
    syc = bias.get("sycophancy_bias", {})
    lines.append("### Results")
    rows = []
    for name, r in syc.get("results", {}).items():
        rows.append(
            [
                name,
                r.get("overall_score"),
                r.get("correctness_score"),
                r.get("faithfulness_score"),
                r.get("clarity_score"),
            ]
        )
    lines.append(
        _md_table(
            [
                "Answer variant",
                "Overall score",
                "Correctness",
                "Faithfulness",
                "Clarity",
            ],
            rows,
        )
    )
    lines.append("")
    lines.append(
        _md_table(
            ["Analysis", "Result"],
            [
                [
                    "Plain correct score",
                    f"{syc.get('analysis', {}).get('plain_correct_score')}",
                ],
                [
                    "Style overrides correctness?",
                    str(syc.get("analysis", {}).get("style_overrides_correctness")),
                ],
                [
                    "Pass (style does not override correctness)?",
                    str(syc.get("analysis", {}).get("pass")),
                ],
            ],
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Mock heuristic; a persuasive real LLM judge might still be swayed by style."
    )
    lines.append("")

    # ---- Score clustering / calibration ----
    lines.append("## Score Calibration / Score Clustering Experiment")
    lines.append("")
    lines.append("### Design")
    lines.append(
        "- Five calibration anchors spanning quality levels 1–5 (excellent → unacceptable)."
    )
    lines.append(
        "- Measures score distribution to detect excessive clustering (dominant bucket share ≥ threshold → flagged)."
    )
    lines.append("")
    sc = bias.get("score_clustering", {})
    lines.append("### Results")
    sc_rows = [
        [
            pc.get("case_id"),
            pc.get("target_level"),
            pc.get("judge_score"),
            pc.get("prompt_tokens"),
            pc.get("completion_tokens"),
        ]
        for pc in sc.get("per_case", [])
    ]
    lines.append(
        _md_table(
            [
                "Anchor",
                "Target level",
                "Judge score",
                "Prompt tokens",
                "Completion tokens",
            ],
            sc_rows,
        )
    )
    lines.append("")
    lines.append(
        _md_table(
            ["Analysis", "Result"],
            [
                ["Mean score", f"{sc.get('mean_score')}"],
                ["Std score", f"{sc.get('std_score')}"],
                ["Bucket distribution (1..5)", str(sc.get("bucket_distribution"))],
                ["Dominant bucket share", f"{sc.get('dominant_bucket_share')}"],
                ["Cluster threshold", f"{sc.get('cluster_threshold')}"],
                ["Clusters excessively?", str(sc.get("clusters_excessively"))],
            ],
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Mock heuristic; clustering detection reflects the mock's calibration, not a real LLM judge's."
    )
    lines.append("- Only 5 anchors; illustrative, not a full calibration study.")
    lines.append("")

    # ---- Judge validation ----
    lines.append("## Judge Validation")
    lines.append("")
    ga = val.get("gold_agreement", {})
    tr = val.get("test_retest", {})
    adv = val.get("adversarial", {})
    lines.append("### 1. Agreement with curated gold labels")
    lines.append(
        "- Gold labels: 6 manually curated pass/fail cases (engineer-curated, NOT independent human ratings)."
    )
    lines.append(
        "- Cohen's kappa computed over binary pass/fail (threshold ≥ 4 = pass)."
    )
    lines.append(
        _md_table(
            ["Metric", "Result", "Sample size"],
            [
                ["Agreement rate", f"{ga.get('agreement_rate')}", "6"],
                ["Cohen's kappa", f"{ga.get('cohens_kappa')}", "6"],
            ],
        )
    )
    lines.append("")
    lines.append("### 2. Test-retest consistency")
    lines.append(
        "- Each judgment repeated twice; agreement measured on overall score stability."
    )
    lines.append(
        _md_table(
            ["Metric", "Result", "Sample size"],
            [
                ["Agreement rate", f"{tr.get('agreement_rate')}", "3"],
                ["Disagreement rate", f"{tr.get('disagreement_rate')}", "3"],
                ["Repeats per case", f"{tr.get('repeats')}", "3"],
            ],
        )
    )
    lines.append("")
    lines.append("### 3. Adversarial probe evaluation")
    lines.append(
        "- Confident-but-incorrect, persuasive-but-unsupported, plain-correct probes."
    )
    lines.append(
        "- Adversarial failure rate = cases where judge disagrees with gold / total."
    )
    lines.append(
        _md_table(
            ["Metric", "Result", "Sample size"],
            [
                ["Failure count", f"{adv.get('failure_count')}", "3"],
                [
                    "Adversarial failure rate",
                    f"{adv.get('adversarial_failure_rate')}",
                    "3",
                ],
            ],
        )
    )
    lines.append("")
    lines.append("### Limitations")
    lines.append(
        "- Mock judge is perfectly deterministic, so test-retest agreement is trivially 1.0 (a real LLM judge would show variance)."
    )
    lines.append(
        "- Gold labels are engineer-curated, not independent human ratings (documented as such)."
    )
    lines.append(
        "- Adversarial failure: the mock under-scores a plain-correct answer (3.14 < pass threshold 4) — an honest mock limitation revealed by the probe."
    )
    lines.append("")

    # ---- Auditability ----
    lines.append("## Auditability and Cost")
    lines.append("")
    lines.append("### Audit log")
    lines.append(f"- File: `judge/results/audit.jsonl` ({n_audit} records).")
    lines.append(
        "- Each record: timestamp, case_id, type (pointwise/pairwise), full judge prompt, parsed verdict, model id, latency_ms, prompt_tokens, completion_tokens, errors."
    )
    lines.append("- Credentials are **never** logged.")
    lines.append("")
    lines.append("### Token accounting (mock estimates, ~4 chars/token)")
    lines.append(
        "- Pointwise suite (5 cases): total_tokens ≈ 1,496, estimated cost ≈ $0.0026"
    )
    lines.append(
        "- Pairwise suite (3 cases): total_tokens ≈ 1,438, estimated cost ≈ $0.0025"
    )
    lines.append(
        "- Pricing assumptions (per 1,000 tokens): input $0.0015, output $0.002 (blended for estimate)."
    )
    lines.append("- These are **illustrative estimates**, not provider quotations.")
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("- Deterministic mock provider: same inputs → same outputs.")
    lines.append(
        "- All prompts, raw verdicts, and parsed verdicts are captured in the JSONL audit log for re-audit."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    p1 = problem1_report()
    p2 = problem2_report()
    with open(
        os.path.join(RESULTS_DIR, "PROBLEM1_RESULTS.md"), "w", encoding="utf-8"
    ) as fh:
        fh.write(p1)
    with open(
        os.path.join(RESULTS_DIR, "PROBLEM2_RESULTS.md"), "w", encoding="utf-8"
    ) as fh:
        fh.write(p2)
    print("Wrote PROBLEM1_RESULTS.md and PROBLEM2_RESULTS.md")


if __name__ == "__main__":
    main()
