"""Pydantic schemas for the LLM-as-Judge evaluation pipeline.

Supports pointwise test cases and pairwise A/B comparisons, with structured
verdicts produced by the judge.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TestCase(BaseModel):
    """A single pointwise test case."""

    case_id: str
    input: str
    system_prompt: Optional[str] = None
    model_output: str
    expected_output: Optional[str] = None
    criteria: Optional[List[str]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ABTestCase(BaseModel):
    """A single pairwise A/B test case with two candidate outputs."""

    case_id: str
    input: str
    system_prompt: Optional[str] = None
    output_a: str
    output_b: str
    expected_output: Optional[str] = None
    criteria: Optional[List[str]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(ge=1, le=5)
    rationale: str
    evidence: str


class PointwiseVerdict(BaseModel):
    case_id: str
    overall_score: float = Field(ge=1, le=5)
    criterion_scores: List[CriterionScore]
    confidence: str = Field(default="medium")  # low | medium | high
    explanation: str
    method: str = "llm_judge"  # llm_judge | heuristic
    provider: str = "mock"  # mock | openai_compatible
    provider_mode: str = "mock"  # mock | real
    api_call_count: int = 0


class PairwiseVerdict(BaseModel):
    case_id: str
    winner: str = Field(default="tie")  # "A" | "B" | "tie" | "inconclusive"
    confidence: str = Field(default="medium")
    criterion_scores: List[CriterionScore] = Field(
        default_factory=list,
        description="Per-criterion comparison (scores reflect A minus B tendency).",
    )
    explanation: str
    method: str = "llm_judge"  # llm_judge | heuristic
    provider: str = "mock"  # mock | openai_compatible
    provider_mode: str = "mock"  # mock | real
    api_call_count: int = 0


class JudgedCase(BaseModel):
    case_id: str
    verdict: dict  # PointwiseVerdict or PairwiseVerdict as dict
    tokens: Optional[dict] = None
    latency_ms: Optional[float] = None
    error: Optional[str] = None
    provider: str = "mock"
    provider_mode: str = "mock"
    api_call_count: int = 0


class SuiteResult(BaseModel):
    suite_id: str
    total_cases: int
    mode: str  # pointwise | pairwise
    provider: str = "mock"
    provider_mode: str = "mock"
    api_call_count: int = 0
    pass_rate: Optional[float] = None
    mean_score: Optional[float] = None
    per_criterion_mean: Dict[str, float] = Field(default_factory=dict)
    win_rate_a: Optional[float] = None
    win_rate_b: Optional[float] = None
    tie_rate: Optional[float] = None
    position_flip_rate: Optional[float] = None
    test_retest_agreement: Optional[float] = None
    adversarial_failure_rate: Optional[float] = None
    total_tokens: Optional[int] = None
    total_prompt_tokens: Optional[int] = None
    total_completion_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    judged_cases: List[JudgedCase] = Field(default_factory=list)


__all__ = [
    "TestCase",
    "ABTestCase",
    "CriterionScore",
    "PointwiseVerdict",
    "PairwiseVerdict",
    "JudgedCase",
    "SuiteResult",
]
