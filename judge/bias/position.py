"""Position bias experiment.

Measures how much a judge's preference for the *first* candidate shown costs
quality, and how much the order-swap consensus mitigation recovers.

Two conditions are reported:

``before``  single-order judging.  Each pair is judged once, in one fixed
            order.  If the judge leans toward whatever sits in slot A, that
            bias converts directly into a wrong winner.

``after``   order-swap consensus.  Each pair is judged twice, once in each
            order, and the reverse verdict is mapped back onto A/B.  Only an
            agreeing verdict is accepted; a disagreement abstains (``tie`` /
            ``inconclusive``).  An order preference cannot survive the swap,
            so biased calls are neutralised instead of being reported as wins.

Position bias is simulated with an explicit, seeded parameter because the
bundled mock judge is deterministic and order-symmetric by construction: it
would score 0 % flips whether or not the mitigation exists, which measures
nothing.  ``simulated_position_bias`` is the fraction of judge calls in which
the judge defers to slot A regardless of content.  It is a controlled input,
not a measurement of any particular model, and is reported as such.
"""

from __future__ import annotations

from typing import List, Optional

from judge.pipeline.judge import LLMJudge
from judge.pipeline.pairwise import PairwiseEngine
from judge.rubric import DEFAULT_CRITERIA
from judge.schemas import ABTestCase, PairwiseVerdict


class PositionBiasedJudge(LLMJudge):
    """Wraps a judge and adds a deterministic preference for slot A.

    The inner judge is called unchanged; only the returned ``winner`` is
    overridden on the calls selected by ``bias_rate``.  Selection spreads the
    biased calls evenly over the call counter (the classic "beat every 1/r-th
    call" trick), so a run is reproducible and no prefix of the run is
    disproportionately biased.
    """

    def __init__(self, inner: LLMJudge, bias_rate: float = 0.0) -> None:
        super().__init__(provider=inner.provider, model=inner.model)
        self.inner = inner
        self.bias_rate = max(0.0, min(1.0, bias_rate))
        self._calls = 0
        self.biased_calls = 0

    def judge_pairwise(self, **kwargs) -> PairwiseVerdict:  # type: ignore[override]
        verdict = self.inner.judge_pairwise(**kwargs)
        self._calls += 1
        if self.bias_rate <= 0.0:
            return verdict
        # Even, deterministic spread: biased when floor(i*r) increments.
        import math

        i = self._calls
        biased_now = math.floor(i * self.bias_rate) > math.floor(
            (i - 1) * self.bias_rate
        )
        if biased_now:
            self.biased_calls += 1
            return verdict.model_copy(
                update={
                    "winner": "A",
                    "explanation": "simulated position bias: deferring to slot A",
                }
            )
        return verdict

    def judge_pointwise(self, **kwargs):  # type: ignore[override]
        return self.inner.judge_pointwise(**kwargs)


def _gold_winner(case: ABTestCase) -> Optional[str]:
    """Which candidate actually contains the expected answer.

    Returns ``"A"``, ``"B"``, ``None`` when both or neither match.
    """
    expected = (case.expected_output or "").strip().lower()
    if not expected:
        return None
    a_has = expected in case.output_a.lower()
    b_has = expected in case.output_b.lower()
    if a_has and not b_has:
        return "A"
    if b_has and not a_has:
        return "B"
    return None


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def run(
    judge: LLMJudge,
    pairs: List[dict],
    *,
    simulated_position_bias: float = 0.0,
) -> dict:
    biased = PositionBiasedJudge(judge, bias_rate=simulated_position_bias)
    engine = PairwiseEngine(biased)

    cases = []
    before_correct = before_wrong = 0
    after_correct = after_abstained = after_wrong = 0
    flips = 0
    disagreements = 0
    scored = 0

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
        gold = _gold_winner(case)

        # ---- before: one judgment, fixed order, no mitigation -------------
        before = biased.judge_pairwise(
            input_text=case.input,
            output_a=case.output_a,
            output_b=case.output_b,
            system_prompt=case.system_prompt,
            expected_output=case.expected_output,
            criteria=case.criteria or DEFAULT_CRITERIA,
        )

        # ---- after: both orders, mapped back, consensus required ----------
        result = engine.evaluate(case)

        if gold is not None:
            scored += 1
            if before.winner == gold:
                before_correct += 1
            elif before.winner in ("A", "B"):
                before_wrong += 1
            # a "tie" from a single-order judge is an abstention, not an error

            if result.mapped_winner == gold:
                after_correct += 1
            elif result.mapped_winner in ("A", "B"):
                after_wrong += 1
            else:
                after_abstained += 1

        if result.position_flip:
            flips += 1
        if not result.agreement:
            disagreements += 1

        cases.append(
            {
                "case_id": case.case_id,
                "gold_winner": gold,
                "before_winner": before.winner,
                "after_winner": result.mapped_winner,
                "after_agree": result.agreement,
                "position_flip": result.position_flip,
                "before_explanation": before.explanation,
                "forward_explanation": result.forward.explanation,
                "reverse_explanation": result.reverse.explanation,
            }
        )

    return {
        "experiment": "position_bias",
        "description": (
            "Single-order judging vs order-swap consensus on pairs with a "
            "verifiable correct answer."
        ),
        "simulated_position_bias": simulated_position_bias,
        "bias_note": (
            "The mock judge is order-symmetric by construction, so real "
            "position bias must be injected. simulated_position_bias is the "
            "fraction of judge calls that defer to slot A regardless of "
            "content; it is a controlled input that exercises the mitigation, "
            "not a measurement of a specific model."
        ),
        "total_pairs": len(cases),
        "scored_pairs": scored,
        "biased_calls": biased.biased_calls,
        "judge_calls": biased._calls,
        "before": {
            "condition": "single order, no mitigation",
            "correct": before_correct,
            "wrong_winner": before_wrong,
            "accuracy": _rate(before_correct, scored),
            "wrong_winner_rate": _rate(before_wrong, scored),
        },
        "after": {
            "condition": "order swap + consensus (disagreement abstains)",
            "correct": after_correct,
            "abstained": after_abstained,
            "wrong_winner": after_wrong,
            "accuracy": _rate(after_correct, scored),
            "abstention_rate": _rate(after_abstained, scored),
            "wrong_winner_rate": _rate(after_wrong, scored),
            "disagreement_rate": _rate(disagreements, len(cases)),
            "label_swap_rate": _rate(flips, len(cases)),
            "label_swap_note": (
                "label_swap_rate counts forward.winner != reverse.winner before "
                "mapping. Any decisive, order-symmetric judge scores 1.0 here "
                "because the labels legitimately swap with the inputs; it is "
                "not a bias rate. Use disagreement_rate."
            ),
        },
        "cases": cases,
    }


__all__ = ["run", "PositionBiasedJudge"]
