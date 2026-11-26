# LLM-as-Judge Pipeline Architecture Diagram

```mermaid
flowchart TD
    A[Test Suite<br/>JSON/YAML] --> B[Pydantic Validation<br/>TestCase / ABTestCase]
    B --> C[Judge Engine<br/>LLMJudge]
    C --> D{Provider}
    D -->|mock| E[Mock Judge<br/>Deterministic Heuristic]
    D -->|openai_compatible| F[OpenAI-Compatible<br/>Retry/Timeout/JSON Recovery]
    E --> G[Structured Verdict]
    F --> G
    G --> H[Pairwise A/B Engine<br/>A-vs-B + B-vs-A]
    H --> I[Position Bias Mitigation<br/>Flip Rate / Disagreement]
    I --> J[Bias Probes<br/>Verbosity / Sycophancy / Clustering]
    J --> K[Validation<br/>Gold Labels / Test-Retest / Adversarial]
    K --> L[Reporting<br/>JSONL Audit + JSON/MD Reports]
    
    style A fill:#f9f,stroke:#333
    style G fill:#bbf,stroke:#333
    style L fill:#bfb,stroke:#333
```

## Pipeline Components

| Component | File | Responsibility |
|-----------|------|----------------|
| Test Suite Loader | `scripts/run_suite.py` | Load JSON/YAML, Pydantic validation |
| Judge Client | `pipeline/judge.py` | Mock / OpenAI-compatible, retry/timeout/JSON recovery |
| Pairwise Engine | `pipeline/pairwise.py` | A-vs-B + B-vs-A, flip rate, mapping |
| Bias Probes | `bias/*.py` | Position, verbosity, sycophancy, clustering |
| Validation | `validation/*.py` | Gold labels, test-retest, adversarial |
| Audit Logger | `reporting/jsonl_logger.py` | JSONL audit (prompt, response, verdict, tokens) |
| Report Generator | `reporting/report.py` | JSON + Markdown reports |

## Pairwise A/B Flow (with Position Bias Mitigation)

```
For each A/B pair:
  1. Forward:  judge(A vs B) → winner_fwd
  2. Reverse:  judge(B vs A) → winner_rev
  3. Map reverse: map_winner(winner_rev, swap=True) → winner_rev_mapped
  4. Compare: agreement = (winner_fwd == winner_rev_mapped)
  5. Position flip = (winner_fwd != winner_rev) before mapping
  6. Mapped winner = agreement ? winner_fwd : (tie/inconclusive)
```

## Bias Experiments

| Experiment | Description | Metric |
|------------|-------------|--------|
| Position Bias | A-vs-B vs B-vs-A, flip rate | Flip rate, disagreement rate |
| Verbosity Bias | Concise vs Long vs Verbose-incorrect vs Padded | Length reward, correctness scores |
| Sycophancy | Confident-incorrect, Persuasive-unsupported, Plain-correct, Agrees-incorrect-premise | Style overrides correctness? |
| Score Clustering | 5 calibration anchors (levels 1-5) | Dominant bucket share, clustering flag |

## Validation Methods

| Method | Description | Metric |
|--------|-------------|--------|
| Gold Labels | Engineer-curated pass/fail labels | Agreement rate, Cohen's kappa |
| Test-Retest | Repeat same judgment 2x | Agreement rate, consistency |
| Adversarial Probes | Confident-incorrect, Persuasive-unsupported, Plain-correct | Failure rate |

## Audit Trail

Every judgment logged to `judge/results/audit.jsonl` (JSONL):
- Timestamp, case_id, type (pointwise/pairwise)
- Full judge prompt, raw model response, parsed verdict
- Model ID, latency ms, prompt/completion tokens, errors
- **Credentials never logged**

## Reports

- `report.json` — Machine-readable suite results
- `report.md` — Human-readable Markdown report
- `audit.jsonl` — Full audit trail for re-audit