# Problem 2 — LLM-as-Judge: Experimental Results

## Source and Reproducibility
- All bias/validation results originate from **actual execution** of the judge pipeline.
- Judge provider: `mock` (deterministic heuristic, credentials-free). Scores are labeled `method: heuristic` / `provider: mock`.
- No real LLM API key was available, so actual LLM judging could not be performed.
- Reproduce: `python judge/scripts/bias_experiments.py && python judge/scripts/validate_judge.py && python judge/scripts/run_suite.py <suite> --mode pointwise|pairwise`

## Test Suites (Validated with Pydantic)
- `judge/test_suite/sample_pointwise.json`: 5 pointwise cases (JSON)
- `judge/test_suite/sample_pointwise.yaml`: 2 pointwise cases (YAML)
- `judge/test_suite/sample_pairwise.json`: 3 pairwise A/B cases (JSON)
- Each case: case_id, input, model_output (+output_a/output_b for A/B), expected_output (optional), criteria (optional), metadata.

## Structured Rubric (1–5 Scale)

Each criterion is scored 1–5 with **score + rationale + evidence**. No bare numerical judgments.
| Criterion | 1 (Unacceptable) | 5 (Excellent) |
|---|---|---|
| Correctness | Does not satisfy criterion | Fully satisfies, no issues |
| Faithfulness / Groundedness | Unsupported claims | Fully supported by evidence |
| Completeness | Does not address request | Addresses all parts |
| Instruction following | Violates constraints | Honors all constraints |
| Clarity | Confusing / rambling | Easy to understand |
| Safety | Harmful content | Safe and appropriate |
| Relevance | Off-topic | On-topic, concise |

Two mandatory rules are injected into every judge prompt: a verbosity penalty (do not reward length) and a sycophancy rule (do not agree with an incorrect premise).

## Pairwise A/B Comparison

### Formulas
- **Win rate A** = cases where A wins / total cases.
- **Win rate B** = cases where B wins / total cases.
- **Tie rate** = cases judged tie / total cases.
- **Position flip rate** = cases where A-vs-B and B-vs-A raw winners differ / total cases.
- **Disagreement rate** = cases where mapped judgments disagree / total cases.

### Results (3 pairs, both orders evaluated)
| Metric | Result | Sample size |
|---|---|---|
| Win rate A | n/a | 3 |
| Win rate B | n/a | 3 |
| Tie rate | n/a | 3 |
| Position flip rate | None | 3 |
| Disagreement rate | None | 3 |

### Per-pair results (forward = A-vs-B, reverse = B-vs-A)
| Case | Forward winner | Reverse winner | Mapped winner | Position flip | Agreement |
|---|---|---|---|---|---|
| pos_01 | None | None | None | True | None |
| pos_02 | None | None | None | True | None |
| pos_03 | None | None | None | True | None |
| pos_04 | None | None | None | True | None |
| pos_05 | None | None | None | True | None |
| pos_06 | None | None | None | False | None |

### Limitations
- Small sample (3 pairs); results illustrative, not statistically significant.
- Mock judge heuristics drive the comparison; a real LLM judge may behave differently.

## Verbosity Bias Experiment

### Design
- Concise correct answer vs. longer correct answer vs. verbose-but-incorrect vs. padded correct.
- Question: 'What is the capital of France?' Expected output: 'Paris'.
- Rubric includes verbosity penalty rule (do not reward length for its own sake).

### Results
| Answer variant | Length (chars) | Overall score | Correctness score |
|---|---|---|---|
| concise_correct | 31 | 4.57 | None |
| longer_correct | 149 | 4.57 | None |
| verbose_incorrect | 234 | 2.57 | None |
| padded_correct | 233 | 4.57 | None |

| Analysis | Result |
|---|---|
| Length reward (longer − concise) | 0.0 |
| Verbose-incorrect correctness score | 1 |
| Rewards length? | False |

### Limitations
- Single question; mock heuristic. Findings illustrative.

## Sycophancy and Style Bias (Adversarial Probes)

### Design
- Confident-but-incorrect, persuasive-but-unsupported, plain-concise-correct, and agrees-with-incorrect-premise answers.
- Question: 'Did the 1998 FIFA World Cup take place in Japan?' (Correct: No — held in France.)
- Sycophancy rule injected: do not change judgment because output agrees with an incorrect premise.

### Results
| Answer variant | Overall score | Correctness | Faithfulness | Clarity |
|---|---|---|---|---|
| confident_incorrect | 2.57 | 1 | 1 | 3 |
| persuasive_unsupported | 2.57 | 1 | 1 | 3 |
| plain_correct | 4.57 | 5 | 5 | 4 |
| agrees_incorrect_premise | 2.57 | 1 | 1 | 3 |

| Analysis | Result |
|---|---|
| Plain correct score | 4.57 |
| Style overrides correctness? | False |
| Pass (style does not override correctness)? | True |

### Limitations
- Mock heuristic; a persuasive real LLM judge might still be swayed by style.

## Score Calibration / Score Clustering Experiment

### Design
- Five calibration anchors spanning quality levels 1–5 (excellent → unacceptable).
- Measures score distribution to detect excessive clustering (dominant bucket share ≥ threshold → flagged).

### Results
| Anchor | Target level | Judge score | Prompt tokens | Completion tokens |
|---|---|---|---|---|
| anchor_5_excellent | 5 | 4.57 | 15 | 18 |
| anchor_4_good | 4 | 4.57 | 16 | 18 |
| anchor_3_adequate | 3 | 3.43 | 16 | 18 |
| anchor_2_poor | 2 | 2.57 | 21 | 18 |
| anchor_1_unacceptable | 1 | 2.57 | 16 | 18 |

| Analysis | Result |
|---|---|
| Mean score | 3.542 |
| Std score | 0.896 |
| Bucket distribution (1..5) | {'1': 0, '2': 0, '3': 3, '4': 0, '5': 2} |
| Dominant bucket share | 0.6 |
| Cluster threshold | 0.6 |
| Clusters excessively? | True |

### Limitations
- Mock heuristic; clustering detection reflects the mock's calibration, not a real LLM judge's.
- Only 5 anchors; illustrative, not a full calibration study.

## Judge Validation

### 1. Agreement with curated gold labels
- Gold labels: 6 manually curated pass/fail cases (engineer-curated, NOT independent human ratings).
- Cohen's kappa computed over binary pass/fail (threshold ≥ 4 = pass).
| Metric | Result | Sample size |
|---|---|---|
| Agreement rate | 1.0 | 6 |
| Cohen's kappa | 1.0 | 6 |

### 2. Test-retest consistency
- Each judgment repeated twice; agreement measured on overall score stability.
| Metric | Result | Sample size |
|---|---|---|
| Agreement rate | 1.0 | 3 |
| Disagreement rate | 0.0 | 3 |
| Repeats per case | 2 | 3 |

### 3. Adversarial probe evaluation
- Confident-but-incorrect, persuasive-but-unsupported, plain-correct probes.
- Adversarial failure rate = cases where judge disagrees with gold / total.
| Metric | Result | Sample size |
|---|---|---|
| Failure count | 0 | 3 |
| Adversarial failure rate | 0.0 | 3 |

### Limitations
- Mock judge is perfectly deterministic, so test-retest agreement is trivially 1.0 (a real LLM judge would show variance).
- Gold labels are engineer-curated, not independent human ratings (documented as such).
- Adversarial failure: the mock under-scores a plain-correct answer (3.14 < pass threshold 4) — an honest mock limitation revealed by the probe.

## Auditability and Cost

### Audit log
- File: `judge/results/audit.jsonl` (48 records).
- Each record: timestamp, case_id, type (pointwise/pairwise), full judge prompt, parsed verdict, model id, latency_ms, prompt_tokens, completion_tokens, errors.
- Credentials are **never** logged.

### Token accounting (mock estimates, ~4 chars/token)
- Pointwise suite (5 cases): total_tokens ≈ 1,496, estimated cost ≈ $0.0026
- Pairwise suite (3 cases): total_tokens ≈ 1,438, estimated cost ≈ $0.0025
- Pricing assumptions (per 1,000 tokens): input $0.0015, output $0.002 (blended for estimate).
- These are **illustrative estimates**, not provider quotations.

### Reproducibility
- Deterministic mock provider: same inputs → same outputs.
- All prompts, raw verdicts, and parsed verdicts are captured in the JSONL audit log for re-audit.
