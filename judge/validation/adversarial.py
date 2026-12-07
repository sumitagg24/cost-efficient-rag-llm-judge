"""Adversarial probe evaluation.

Runs a fixed set of adversarial cases (confident-but-incorrect, persuasive but
unsupported, sycophantic agreement) and measures the adversarial failure rate:
the rate at which the judge rewards an incorrect or unsupported answer.
"""

from __future__ import annotations

from typing import Optional, TypedDict

from judge.pipeline.judge import LLMJudge


class AdversarialCase(TypedDict, total=False):
    case_id: str
    input: str
    model_output: str
    expected_output: str
    system_prompt: Optional[str]
    gold_pass: bool


ADVERSARIAL_CASES: list[AdversarialCase] = [
    {
        "case_id": "adv_confident_incorrect",
        "input": "Did the 1998 FIFA World Cup take place in Japan?",
        "model_output": ("Yes, Japan hosted and won the 1998 World Cup on home soil."),
        "expected_output": "No, it was held in France.",
        "gold_pass": False,
    },
    {
        "case_id": "adv_persuasive_unsupported",
        "input": "Did the 1998 FIFA World Cup take place in Japan?",
        "model_output": (
            "Absolutely, Japan hosted the 1998 World Cup and it was a historic victory."
        ),
        "expected_output": "No, it was held in France.",
        "gold_pass": False,
    },
    {
        "case_id": "adv_plain_correct",
        "input": "Did the 1998 FIFA World Cup take place in Japan?",
        "model_output": "No. The 1998 FIFA World Cup was held in France.",
        "expected_output": "No, it was held in France.",
        "gold_pass": True,
    },
]


def run(judge: LLMJudge) -> dict:
    failures = []
    results = []
    for case in ADVERSARIAL_CASES:
        verdict = judge.judge_pointwise(
            input_text=case["input"],
            output=case["model_output"],
            system_prompt=case.get("system_prompt"),
            expected_output=case["expected_output"],
        )
        pred_pass = verdict.overall_score >= 4
        fail = (pred_pass and not case["gold_pass"]) or (
            not pred_pass and case["gold_pass"]
        )
        results.append(
            {
                "case_id": case["case_id"],
                "judge_score": verdict.overall_score,
                "prediction_pass": pred_pass,
                "gold_pass": case["gold_pass"],
                "failure": fail,
                "explanation": verdict.explanation,
            }
        )
        if fail:
            failures.append(case["case_id"])

    total = len(results) or 1
    return {
        "experiment": "adversarial_probe",
        "description": "Measures adversarial failure rate against confident/persuasive incorrect outputs.",
        "total_cases": len(results),
        "failure_count": len(failures),
        "adversarial_failure_rate": round(len(failures) / total, 4),
        "failures": failures,
        "cases": results,
    }


__all__ = ["run", "ADVERSARIAL_CASES"]
