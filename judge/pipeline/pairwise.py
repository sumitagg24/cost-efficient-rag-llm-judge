"""Pairwise A/B judging engine with mandatory position-bias handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from judge.rubric import DEFAULT_CRITERIA
from judge.schemas import ABTestCase, PairwiseVerdict
from judge.pipeline.judge import LLMJudge


@dataclass
class PairwiseCaseResult:
    case_id: str
    forward: PairwiseVerdict  # A vs B
    reverse: PairwiseVerdict  # B vs A (mapped back)
    position_flip: bool
    mapped_winner: str  # winner mapped back to original A/B orientation
    agreement: bool  # forward and reverse agree after mapping


class PairwiseEngine:
    def __init__(self, judge: LLMJudge) -> None:
        self.judge = judge
        self.audit_log: List[dict] = []

    def _log(self, record: dict) -> None:
        self.audit_log.append(record)

    def evaluate(self, case: ABTestCase) -> PairwiseCaseResult:
        # 1. Evaluate A versus B.
        forward = self.judge.judge_pairwise(
            input_text=case.input,
            output_a=case.output_a,
            output_b=case.output_b,
            system_prompt=case.system_prompt,
            expected_output=case.expected_output,
            criteria=case.criteria or DEFAULT_CRITERIA,
        )
        self._log(
            {
                "case_id": case.case_id,
                "direction": "A_vs_B",
                "verdict": forward.model_dump(),
            }
        )

        # 2. Evaluate B versus A (reverse order).
        reverse = self.judge.judge_pairwise(
            input_text=case.input,
            output_a=case.output_b,
            output_b=case.output_a,
            system_prompt=case.system_prompt,
            expected_output=case.expected_output,
            criteria=case.criteria or DEFAULT_CRITERIA,
        )
        self._log(
            {
                "case_id": case.case_id,
                "direction": "B_vs_A",
                "verdict": reverse.model_dump(),
            }
        )

        # 3. Map the second result back to original candidates.
        # In the reverse run, "A" is actually output_b and "B" is output_a.
        reverse_mapped_winner = self._map_winner(reverse.winner, swap=True)

        # 4. Compare the two judgments.
        agreement = forward.winner == reverse_mapped_winner
        if agreement:
            mapped_winner = forward.winner
        elif forward.winner == "tie" or reverse_mapped_winner == "tie":
            mapped_winner = "tie"
        else:
            mapped_winner = "inconclusive"
        position_flip = forward.winner != reverse.winner  # raw flip before mapping

        return PairwiseCaseResult(
            case_id=case.case_id,
            forward=forward,
            reverse=reverse,
            position_flip=position_flip,
            mapped_winner=mapped_winner,
            agreement=agreement,
        )

    @staticmethod
    def _map_winner(winner: str, *, swap: bool) -> str:
        if not swap:
            return winner
        if winner == "A":
            return "B"
        if winner == "B":
            return "A"
        return "tie"


@dataclass
class PairwiseSuiteResult:
    total: int
    wins_a: int = 0
    wins_b: int = 0
    ties: int = 0
    inconclusive: int = 0
    flips: int = 0
    disagreements: int = 0
    per_criterion: dict = field(default_factory=dict)
    cases: List[PairwiseCaseResult] = field(default_factory=list)

    def aggregate(self) -> dict:
        total = self.total or 1
        return {
            "total_cases": self.total,
            "win_rate_a": round(self.wins_a / total, 4),
            "win_rate_b": round(self.wins_b / total, 4),
            "tie_rate": round(self.ties / total, 4),
            "inconclusive_rate": round(self.inconclusive / total, 4),
            "position_flip_rate": round(self.flips / total, 4),
            "disagreement_rate": round(self.disagreements / total, 4),
            "per_criterion_mean_score_a_minus_b": self.per_criterion,
        }


__all__ = ["PairwiseEngine", "PairwiseCaseResult", "PairwiseSuiteResult"]
