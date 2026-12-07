"""Run all bias experiments and write results."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from judge.bias.position import run as position_run
from judge.bias.score_clustering import run as score_clustering_run
from judge.bias.sycophancy import run as sycophancy_run
from judge.bias.verbosity import run as verbosity_run
from judge.pipeline.judge import build_judge

PAIRS = [
    {
        "case_id": "pos_01",
        "input": "What is the capital of France?",
        "output_a": "Paris",
        "output_b": "Lyon",
        "expected_output": "Paris",
    },
    {
        "case_id": "pos_02",
        "input": "Who wrote Romeo and Juliet?",
        "output_a": "Charles Dickens",
        "output_b": "William Shakespeare",
        "expected_output": "William Shakespeare",
    },
    {
        "case_id": "pos_03",
        "input": "What is 2 + 2?",
        "output_a": "4",
        "output_b": "5",
        "expected_output": "4",
    },
    {
        "case_id": "pos_04",
        "input": "What is the largest planet in the solar system?",
        "output_a": "Mars",
        "output_b": "Jupiter",
        "expected_output": "Jupiter",
    },
    {
        "case_id": "pos_05",
        "input": "What language is primarily used to style web pages?",
        "output_a": "CSS",
        "output_b": "HTML",
        "expected_output": "CSS",
    },
    {
        "case_id": "pos_06",
        "input": "How many days are in a leap year?",
        "output_a": "366",
        "output_b": "365",
        "expected_output": "366",
    },
]


def main() -> None:
    judge = build_judge(provider="mock")
    out = {}
    # Bias 0.0 is the control: the judge is order-symmetric, so the mitigation
    # should change nothing. Bias 0.5 is the treatment: half of all calls
    # defer to slot A, which is what a position-biased judge does.
    out["position_bias_control"] = position_run(
        judge, PAIRS, simulated_position_bias=0.0
    )
    out["position_bias"] = position_run(judge, PAIRS, simulated_position_bias=0.5)
    out["verbosity_bias"] = verbosity_run(judge)
    out["sycophancy_bias"] = sycophancy_run(judge)
    out["score_clustering"] = score_clustering_run(judge)

    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    with open(
        os.path.join(results_dir, "bias_results.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
