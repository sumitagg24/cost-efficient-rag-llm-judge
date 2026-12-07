"""Test-retest consistency: run the same judgments twice and measure disagreement."""

from __future__ import annotations

from typing import List

from judge.pipeline.judge import LLMJudge


def run(judge: LLMJudge, cases: List[dict], repeats: int = 2) -> dict:
    """
    cases: list of {case_id, input, model_output, ...}
    Runs each case `repeats` times and measures whether the judge's
    overall_score changes between runs.
    """
    run_results = []
    for case in cases:
        scores = []
        for _ in range(repeats):
            verdict = judge.judge_pointwise(
                input_text=case["input"],
                output=case["model_output"],
                system_prompt=case.get("system_prompt"),
                expected_output=case.get("expected_output"),
            )
            scores.append(verdict.overall_score)
        run_results.append(
            {
                "case_id": case["case_id"],
                "scores": scores,
                "consistent": len(set(scores)) == 1,
            }
        )

    total = len(run_results) or 1
    consistent = sum(1 for r in run_results if r["consistent"])
    return {
        "experiment": "test_retest_consistency",
        "description": "Repeats each judgment and measures score stability.",
        "repeats": repeats,
        "total_cases": len(run_results),
        "consistent_cases": consistent,
        "agreement_rate": round(consistent / total, 4),
        "disagreement_rate": round((total - consistent) / total, 4),
        "cases": run_results,
    }


__all__ = ["run"]
