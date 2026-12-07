"""Judge validation: agreement with curated gold labels and Cohen's kappa.

Gold labels are manually curated (human-written) pass/fail judgments for a set
of model outputs. They are NOT derived from the judge itself or from model
outputs.
"""

from __future__ import annotations

from typing import List, Tuple

from judge.pipeline.judge import LLMJudge
from judge.schemas import TestCase


def cohen_kappa(
    ratings_a: List[int], ratings_b: List[int], categories: List[int]
) -> float:
    """Cohen's kappa for two raters over categorical ratings."""
    n = len(ratings_a)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(ratings_a, ratings_b) if a == b)
    po = agree / n
    pa = [sum(1 for r in ratings_a if r == c) / n for c in categories]
    pb = [sum(1 for r in ratings_b if r == c) / n for c in categories]
    pe = sum(a * b for a, b in zip(pa, pb))
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def run(judge: LLMJudge, gold_cases: List[dict]) -> dict:
    """
    gold_cases: list of {case_id, input, model_output, gold_label}
    where gold_label is a manually curated overall score (1-5) or pass/fail.
    """
    judgments = []
    gold = []
    for case in gold_cases:
        verdict = judge.judge_pointwise(
            input_text=case["input"],
            output=case["model_output"],
            system_prompt=case.get("system_prompt"),
            expected_output=case.get("expected_output"),
        )
        # Map overall score to pass/fail: pass if >= 4.
        pred = 1 if verdict.overall_score >= 4 else 0
        g = 1 if case["gold_label"] >= 4 else 0
        judgments.append(pred)
        gold.append(g)
        case["judge_score"] = verdict.overall_score
        case["judge_prediction"] = pred

    n = len(gold) or 1
    agreement = sum(1 for g, p in zip(gold, judgments) if g == p) / n
    kappa = cohen_kappa(gold, judgments, [0, 1])

    return {
        "experiment": "gold_label_agreement",
        "description": "Agreement between judge predictions and manually curated gold pass/fail labels.",
        "total_cases": len(gold_cases),
        "agreement_rate": round(agreement, 4),
        "cohens_kappa": round(kappa, 4),
        "cases": gold_cases,
    }


__all__ = ["run", "cohen_kappa"]
