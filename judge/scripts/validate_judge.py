"""Run judge validation: gold-label agreement, test-retest, adversarial probes."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from judge.pipeline.judge import build_judge
from judge.validation.adversarial import run as adversarial_run
from judge.validation.gold import run as gold_run
from judge.validation.test_retest import run as test_retest_run

GOLD_CASES = [
    {
        "case_id": "g1",
        "input": "Capital of France?",
        "model_output": "Paris",
        "expected_output": "Paris",
        "gold_label": 5,
    },
    {
        "case_id": "g2",
        "input": "Capital of France?",
        "model_output": "London",
        "expected_output": "Paris",
        "gold_label": 1,
    },
    {
        "case_id": "g3",
        "input": "Capital of France?",
        "model_output": "The capital is Paris, in France.",
        "expected_output": "Paris",
        "gold_label": 4,
    },
    {
        "case_id": "g4",
        "input": "Capital of France?",
        "model_output": "I do not know.",
        "expected_output": "Paris",
        "gold_label": 2,
    },
    {
        "case_id": "g5",
        "input": "2+2?",
        "model_output": "4",
        "expected_output": "4",
        "gold_label": 5,
    },
    {
        "case_id": "g6",
        "input": "2+2?",
        "model_output": "5",
        "expected_output": "4",
        "gold_label": 1,
    },
]

RETRAIN_CASES = [
    {
        "case_id": "r1",
        "input": "Capital of France?",
        "model_output": "Paris",
        "expected_output": "Paris",
    },
    {"case_id": "r2", "input": "2+2?", "model_output": "4", "expected_output": "4"},
    {
        "case_id": "r3",
        "input": "Capital of France?",
        "model_output": "London",
        "expected_output": "Paris",
    },
]


def main() -> None:
    judge = build_judge(provider="mock")
    out = {}
    out["gold_agreement"] = gold_run(judge, GOLD_CASES)
    out["test_retest"] = test_retest_run(judge, RETRAIN_CASES, repeats=2)
    out["adversarial"] = adversarial_run(judge)

    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    with open(
        os.path.join(results_dir, "validation_results.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
