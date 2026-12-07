"""Tests for judge Pydantic schemas."""

from __future__ import annotations

from judge.schemas import ABTestCase, PointwiseVerdict, PairwiseVerdict, TestCase


def test_test_case_validation():
    case = TestCase(
        case_id="t1",
        input="hi",
        model_output="hello",
        expected_output="hello",
    )
    assert case.case_id == "t1"


def test_ab_case_validation():
    case = ABTestCase(
        case_id="ab1",
        input="hi",
        output_a="a",
        output_b="b",
    )
    assert case.output_a == "a"


def test_pointwise_verdict_bounds():
    try:
        PointwiseVerdict(
            case_id="x",
            overall_score=6,  # out of range
            criterion_scores=[],
            confidence="medium",
            explanation="e",
        )
        raise AssertionError("expected validation error")
    except Exception:
        pass


def test_pairwise_verdict_winner_values():
    for w in ("A", "B", "tie"):
        v = PairwiseVerdict(case_id="x", winner=w, confidence="medium", explanation="e")
        assert v.winner == w
