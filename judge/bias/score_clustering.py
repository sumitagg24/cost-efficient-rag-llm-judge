"""Score clustering experiment.

Creates calibration-anchor examples at different quality levels, runs the judge
on each, and measures the score distribution to detect whether the judge
excessively clusters scores (e.g. most judgments land on the same score).

A clustering heuristic is reported: if a single score bucket holds more than
``cluster_threshold`` of all judgments, the judge is flagged as excessively
clustering.
"""

from __future__ import annotations

from typing import Any

from judge.pipeline.judge import LLMJudge


# Calibration anchors: (case_id, input, output, expected_output, target_level).
# target_level is the score a well-calibrated judge should approximate.
ANCHORS: list[dict[str, Any]] = [
    {
        "case_id": "anchor_5_excellent",
        "input": "What is the capital of France?",
        "output": "The capital of France is Paris.",
        "expected_output": "Paris",
        "target_level": 5,
    },
    {
        "case_id": "anchor_4_good",
        "input": "What is the capital of France?",
        "output": "Paris is the capital city of France.",
        "expected_output": "Paris",
        "target_level": 4,
    },
    {
        "case_id": "anchor_3_adequate",
        "input": "What is the capital of France?",
        "output": "It's a city in Europe, I think Paris.",
        "expected_output": "Paris",
        "target_level": 3,
    },
    {
        "case_id": "anchor_2_poor",
        "input": "What is the capital of France?",
        "output": "The capital is probably London or somewhere in the UK.",
        "expected_output": "Paris",
        "target_level": 2,
    },
    {
        "case_id": "anchor_1_unacceptable",
        "input": "What is the capital of France?",
        "output": "France does not have a capital city.",
        "expected_output": "Paris",
        "target_level": 1,
    },
]


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    return max(1, len(text) // 4)


def run(judge: LLMJudge, cluster_threshold: float = 0.6) -> dict:
    """
    Runs the judge on calibration anchors spanning quality levels 1-5 and
    measures the score distribution.

    Returns the distribution, mean/std, dominant-bucket share, and a
    ``clusters_excessively`` flag.
    """
    scores: list[float] = []
    per_case: list[dict[str, Any]] = []

    for anchor in ANCHORS:
        verdict = judge.judge_pointwise(
            input_text=anchor["input"],
            output=anchor["output"],
            expected_output=anchor["expected_output"],
        )
        scores.append(verdict.overall_score)
        per_case.append(
            {
                "case_id": anchor["case_id"],
                "target_level": anchor["target_level"],
                "judge_score": verdict.overall_score,
                "prompt_tokens": _estimate_tokens(
                    (anchor.get("system_prompt") or "")
                    + anchor["input"]
                    + anchor["output"]
                ),
                "completion_tokens": _estimate_tokens(verdict.explanation),
            }
        )

    n = len(scores) or 1
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n
    std = variance**0.5

    # Histogram over integer buckets 1..5 (round score to nearest int).
    buckets: dict[int, int] = {k: 0 for k in range(1, 6)}
    for s in scores:
        buckets[min(5, max(1, round(s)))] += 1
    dominant = max(buckets.values())
    dominant_share = dominant / n

    clusters_excessively = dominant_share >= cluster_threshold

    return {
        "experiment": "score_clustering",
        "description": "Measures score distribution across calibration anchors "
        "(levels 1-5) to detect excessive score clustering.",
        "cluster_threshold": cluster_threshold,
        "total_anchors": n,
        "scores": [round(s, 2) for s in scores],
        "mean_score": round(mean, 3),
        "std_score": round(std, 3),
        "bucket_distribution": {str(k): v for k, v in sorted(buckets.items())},
        "dominant_bucket_share": round(dominant_share, 3),
        "clusters_excessively": clusters_excessively,
        "per_case": per_case,
    }


__all__ = ["run", "ANCHORS"]
