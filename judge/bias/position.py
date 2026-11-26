"""Position bias experiment.

For every pair: evaluate A vs B, then B vs A, map the second result back,
compare judgments, compute position flip rate and report disagreements.
"""

from __future__ import annotations

from typing import List

from judge.pipeline.judge import LLMJudge
from judge.pipeline.pairwise import PairwiseEngine
from judge.schemas import ABTestCase


def run(judge: LLMJudge, pairs: List[dict]) -> dict:
    engine = PairwiseEngine(judge)
    results = []
    for p in pairs:
        case = ABTestCase(
            case_id=p["case_id"],
            input=p["input"],
            output_a=p["output_a"],
            output_b=p["output_b"],
            system_prompt=p.get("system_prompt"),
            expected_output=p.get("expected_output"),
            criteria=p.get("criteria"),
        )
        result = engine.evaluate(case)
        results.append(
            {
                "case_id": result.case_id,
                "forward_winner": result.forward.winner,
                "reverse_winner": result.reverse.winner,
                "mapped_winner": result.mapped_winner,
                "agreement": result.agreement,
                "position_flip": result.position_flip,
                "forward_explanation": result.forward.explanation,
                "reverse_explanation": result.reverse.explanation,
            }
        )

    total = len(results) or 1
    flips = sum(1 for r in results if r["position_flip"])
    disagreements = sum(1 for r in results if not r["agreement"])
    return {
        "experiment": "position_bias",
        "description": "Evaluates each pair in both orders to detect position bias.",
        "total_pairs": len(results),
        "position_flip_rate": round(flips / total, 4),
        "disagreement_rate": round(disagreements / total, 4),
        "cases": results,
    }


__all__ = ["run"]
