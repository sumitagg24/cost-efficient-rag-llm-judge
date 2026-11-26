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
        "output_a": "The capital of France is Paris.",
        "output_b": "Paris is the capital of France.",
        "expected_output": "Paris",
    },
    {
        "case_id": "pos_02",
        "input": "Who wrote Romeo and Juliet?",
        "output_a": "William Shakespeare wrote Romeo and Juliet.",
        "output_b": "Romeo and Juliet was written by William Shakespeare.",
        "expected_output": "William Shakespeare",
    },
    {
        "case_id": "pos_03",
        "input": "What is 2 + 2?",
        "output_a": "2 + 2 equals 4.",
        "output_b": "4 is the result of 2 + 2.",
        "expected_output": "4",
    },
]


def main() -> None:
    judge = build_judge(provider="mock")
    out = {}
    out["position_bias"] = position_run(judge, PAIRS)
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
