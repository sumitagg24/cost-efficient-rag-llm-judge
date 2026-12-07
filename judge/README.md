# Problem 2 — LLM-as-Judge Evaluation Pipeline

## Overview

An independent evaluation system that uses an LLM judge to assess the quality of
model-generated responses. It supports **structured scoring**, **pairwise A/B
comparisons** (primary mode), **bias detection and mitigation** (position,
verbosity, sycophancy/style), and **judge validation** (gold-label agreement,
test-retest consistency, adversarial probes).

Everything runs offline with a deterministic **mock judge** (no credentials
required). A real LLM judge can be plugged in via an OpenAI-compatible endpoint.

## Architecture

```
Test Suite (JSON/YAML) ──▶ Pydantic validation ──▶ Judge Engine
                                              │
                                              │  provider: mock | openai_compatible
                                              ▼
                                    ┌──────────────────┐
                                    │   LLM Judge      │
                                    │  (retry, timeout,│
                                    │  malformed JSON  │
                                    │  recovery, strict│
                                    │  verdict val.)   │
                                    └────────┬─────────┘
                                             │
      ┌──────────────────┬───────────────────┴───────────────────┐
      ▼                  ▼                                       ▼
  Pointwise          Pairwise A/B                           Position-bias
  scoring            (A-vs-B + B-vs-A)                       mitigation
                                                   (map back, flip rate)
                                              │
                                              ▼
                                    ┌──────────────────┐
                                    │   Bias probes    │
                                    │ verbosity,       │
                                    │ sycophancy/style │
                                    └────────┬─────────┘
                                             │
                                             ▼
                                    ┌──────────────────┐
                                    │   Validation     │
                                    │ gold labels,     │
                                    │ test-retest,     │
                                    │ adversarial      │
                                    └────────┬─────────┘
                                             │
                                             ▼
                                    ┌──────────────────┐
                                    │  Reporting       │
                                    │ JSONL audit log  │
                                    │ JSON + MD reports│
                                    └──────────────────┘
```

## Components

| Module | Responsibility |
|--------|----------------|
| `schemas.py` | Pydantic schemas: TestCase, ABTestCase, CriterionScore, PointwiseVerdict, PairwiseVerdict, SuiteResult |
| `rubric.py` | Documented 1–5 rubric: Correctness, Faithfulness, Completeness, Instruction following, Clarity, Safety, Relevance; verbosity & sycophancy rules |
| `pipeline/judge.py` | Pluggable LLM judge client: mock / openai_compatible; retry, timeout, malformed-JSON recovery, strict verdict validation |
| `pipeline/pairwise.py` | Pairwise A/B engine with mandatory position-bias handling (A-vs-B, B-vs-A, map back, flip rate) |
| `bias/position.py` | Position bias experiment (flip rate, disagreements) |
| `bias/verbosity.py` | Verbosity bias experiment (concise vs long vs verbose-incorrect vs padded) |
| `bias/sycophancy.py` | Sycophancy/style bias adversarial probes |
| `validation/gold.py` | Gold-label agreement + Cohen's kappa |
| `validation/test_retest.py` | Test-retest consistency |
| `validation/adversarial.py` | Adversarial probe failure rate |
| `reporting/jsonl_logger.py` | JSONL audit log (prompt, raw response, verdict, model, tokens, duration, errors — never credentials) |
| `reporting/report.py` | JSON + Markdown suite-level reports |
| `scripts/run_suite.py` | Runnable pointwise/pairwise suite runner |
| `scripts/bias_experiments.py` | All bias experiments |
| `scripts/validate_judge.py` | All validation experiments |

## Rubric (1–5 scale)

Each criterion includes a score, rationale, and evidence:

1. Correctness
2. Faithfulness / Groundedness
3. Completeness
4. Instruction following
5. Clarity
6. Safety
7. Relevance

Two mandatory rules are injected into every judge prompt:
- **Verbatim penalty rule:** do not reward length for its own sake.
- **Sycophancy rule:** do not change judgment because output agrees with an incorrect premise.

## Position bias mitigation (mandatory)

For every pair:
1. Judge A versus B.
2. Judge B versus A.
3. Map the second result back to the original candidates.
4. Compare the two judgments.
5. Report position flip rate and disagreements.

## Test suites

- `judge/test_suite/sample_pointwise.json` — 5 pointwise cases (JSON)
- `judge/test_suite/sample_pointwise.yaml` — 2 pointwise cases (YAML)
- `judge/test_suite/sample_pairwise.json` — 3 pairwise cases (JSON)

Each case: `case_id`, `input`, `model_output` (+`output_a`/`output_b` for A/B),
`expected_output` (optional), `criteria` (optional), `metadata`.

## Run

```bash
source .venv/bin/activate
pip install -r requirements.txt

# Pointwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results

# Pairwise suite
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results

# YAML suite
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.yaml \
    --mode pointwise --out judge/results

# Bias experiments
python judge/scripts/bias_experiments.py

# Judge validation
python judge/scripts/validate_judge.py

# Tests
pytest judge/tests
```

Outputs in `judge/results/`: `audit.jsonl`, `report.json`, `report.md`,
`bias_results.json`, `validation_results.json`.

## Measured results (mock judge)

**Pointwise suite** (5 cases): pass_rate 0.40, mean_score 3.91,
per-criterion means: correctness 3.4, faithfulness 3.4, completeness 4.0,
instruction_following 4.0, clarity 4.0, safety 5.0, relevance 3.6.

**Pairwise suite** (3 cases): win_rate_a 0.3333, win_rate_b 0.0,
tie_rate 0.6667, position_flip_rate 0.3333.

**Bias experiments:**
- Position bias: 0 flips, 0 disagreements (consistent across orderings).
- Verbosity bias: longer-vs-concise reward 0.0; verbose-incorrect correctness 1
  (judge does not reward length over correctness).
- Sycophancy: plain_correct 3.71, style_overrides_correctness false (pass).

**Judge validation:**
- Gold-label agreement: 1.0, Cohen's kappa: 1.0 (6 curated gold cases).
- Test-retest: agreement 1.0, disagreement rate 0.0 (deterministic mock).
- Adversarial: failure rate 0.3333 (1 of 3 — the mock flags the plain-correct
  case as a mismatch due to heuristic phrasing; documented as mock limitation).

## Auditability

Every judge run appends to `judge/results/audit.jsonl` (JSONL), one record per
judgment containing: timestamp, case_id, type (pointwise/pairwise), the full
judge prompt, raw model response (mock returns JSON), parsed verdict, model id,
latency ms, and errors. Credentials are never logged.

## Limitations

- The mock judge is a deterministic heuristic, not a real LLM — results are
  illustrative and clearly labeled `method: heuristic` / `provider: mock`.
  Configure `JUDGE_PROVIDER=openai_compatible` + `JUDGE_BASE_URL` for real LLM
  judgments.
- Gold labels are manually curated by the engineer, not independent human
  raters (documented as such).
- Score clustering IS measured (`judge/bias/score_clustering.py`, 5 calibration
  anchors); the mock's clustering reflects the mock's calibration, not a real
  LLM judge's — a real judge would be needed for that analysis.
- Mock judge is perfectly deterministic, so test-retest agreement is trivially
  1.0 (a real LLM judge would show variance).
- Adversarial probe: the mock under-scores a plain-correct answer (3.14 < pass
  threshold 4) — an honest mock limitation revealed by the probe.