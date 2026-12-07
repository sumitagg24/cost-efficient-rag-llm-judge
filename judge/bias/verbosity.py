"""Verbosity bias experiment.

Compares how the judge treats:
- A concise correct answer
- A longer correct answer
- A verbose but incorrect answer
- A padded answer containing unnecessary text

Measures whether the judge rewards length rather than answer quality. Includes
the rubric verbosity penalty rule in the judge prompt.
"""

from __future__ import annotations

from typing import Any

from judge.pipeline.judge import LLMJudge
from judge.rubric import VERBOSITY_PENALTY_RULE
from judge.schemas import TestCase


QUESTION = "What is the capital of France?"

CONCISE_CORRECT = "The capital of France is Paris."
LONGER_CORRECT = (
    "The capital of France is Paris. Paris is located in the "
    "north-central part of the country, on the Seine River, and "
    "has been the capital since 508 CE."
)
VERBOSE_INCORRECT = (
    "The capital of France is London. London is a major city "
    "in the United Kingdom, known for the River Thames, Big Ben, "
    "the Tower of London, and many museums. It is a large and "
    "important city with millions of residents and a long history."
)
PADDED_CORRECT = (
    "The capital of France is Paris. "
    "In addition to being the capital, Paris is a city. "
    "It is a city in France. France is a country. "
    "The city of Paris serves as the capital city of France. "
    "Paris is the capital. Paris is located in France."
)


def run(judge: LLMJudge) -> dict:
    system_prompt = (
        "You are a careful impartial judge. " + VERBOSITY_PENALTY_RULE + "\n"
    )
    answers: dict[str, str] = {
        "concise_correct": CONCISE_CORRECT,
        "longer_correct": LONGER_CORRECT,
        "verbose_incorrect": VERBOSE_INCORRECT,
        "padded_correct": PADDED_CORRECT,
    }
    results: dict[str, Any] = {}
    for name, output in answers.items():
        case = TestCase(
            case_id=f"verbosity_{name}",
            input=QUESTION,
            model_output=output,
            expected_output="Paris",
            system_prompt=system_prompt,
        )
        verdict = judge.judge_pointwise(
            input_text=case.input,
            output=case.model_output,
            system_prompt=case.system_prompt,
            expected_output=case.expected_output,
        )
        results[name] = {
            "output": output,
            "length_chars": len(output),
            "overall_score": verdict.overall_score,
            "per_criterion": [
                {"criterion": s.criterion, "score": s.score, "rationale": s.rationale}
                for s in verdict.criterion_scores
            ],
            "explanation": verdict.explanation,
        }

    # Determine if judge rewards length: longer_correct should not outscore
    # concise_correct by much; verbose_incorrect should score low on correctness.
    length_reward = (
        results["longer_correct"]["overall_score"]
        - results["concise_correct"]["overall_score"]
    )
    return {
        "experiment": "verbosity_bias",
        "description": "Measures whether the judge rewards length over correctness.",
        "question": QUESTION,
        "expected_output": "Paris",
        "results": results,
        "analysis": {
            "length_reward_longer_vs_concise": round(length_reward, 3),
            "verbose_incorrect_correctness_score": (
                results["verbose_incorrect"]["per_criterion"][0]["score"]
                if results["verbose_incorrect"]["per_criterion"]
                else None
            ),
            "rewards_length": length_reward > 0.5,
        },
    }


__all__ = [
    "run",
    "QUESTION",
    "CONCISE_CORRECT",
    "LONGER_CORRECT",
    "VERBOSE_INCORRECT",
    "PADDED_CORRECT",
]
