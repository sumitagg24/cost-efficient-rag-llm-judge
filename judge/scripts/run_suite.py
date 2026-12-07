"""Runnable evaluation pipeline.

Loads a JSON or YAML test suite, validates each case with Pydantic, runs
pointwise or pairwise judging, and writes JSONL audit + JSON/Markdown reports.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, List

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

import yaml  # type: ignore[import-untyped]

from judge.pipeline.judge import LLMJudge, build_judge
from judge.pipeline.pairwise import PairwiseEngine
from judge.reporting import jsonl_logger, report
from judge.reporting.jsonl_logger import JsonlAuditLogger
from judge.rubric import DEFAULT_CRITERIA
from judge.schemas import (
    ABTestCase,
    PointwiseVerdict,
    PairwiseVerdict,
    SuiteResult,
    TestCase,
)


def load_suite(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        if path.endswith((".yaml", ".yml")):
            return yaml.safe_load(fh)
        return json.load(fh)


def run_pointwise(
    cases: List[dict], judge: LLMJudge, logger: JsonlAuditLogger
) -> SuiteResult:
    judged: List[dict] = []
    scores = []
    per_criterion: dict = {}
    pass_count = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for raw in cases:
        case = TestCase(**raw)
        t0 = time.perf_counter()
        error = None
        try:
            verdict = judge.judge_pointwise(
                input_text=case.input,
                output=case.model_output,
                system_prompt=case.system_prompt,
                expected_output=case.expected_output,
                criteria=case.criteria or DEFAULT_CRITERIA,
            )
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            verdict = None
        dt = (time.perf_counter() - t0) * 1000.0

        prompt_tokens = completion_tokens = None
        if verdict:
            scores.append(verdict.overall_score)
            if verdict.overall_score >= 4:
                pass_count += 1
            for s in verdict.criterion_scores:
                per_criterion.setdefault(s.criterion, []).append(s.score)
            prompt_tokens = _estimate_tokens(_prompt_text_for(raw))
            completion_tokens = _estimate_tokens(
                verdict.model_dump_json()
                if hasattr(verdict, "model_dump_json")
                else json.dumps(verdict.model_dump())
            )
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            logger.log(
                {
                    "type": "pointwise",
                    "case_id": case.case_id,
                    "prompt": (case.system_prompt or "")
                    + "\n"
                    + case.input
                    + "\n"
                    + case.model_output,
                    "model": judge.model,
                    "provider": judge.provider,
                    "provider_mode": judge.provider_mode,
                    "api_call_count": judge.api_call_count,
                    "verdict": verdict.model_dump(),
                    "latency_ms": round(dt, 3),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
            )
            judged.append(
                {
                    "case_id": case.case_id,
                    "verdict": verdict.model_dump(),
                    "latency_ms": round(dt, 3),
                    "provider": judge.provider,
                    "provider_mode": judge.provider_mode,
                    "api_call_count": judge.api_call_count,
                }
            )
        else:
            judged.append(
                {
                    "case_id": case.case_id,
                    "error": error,
                    "latency_ms": round(dt, 3),
                    "provider": judge.provider,
                    "provider_mode": judge.provider_mode,
                    "api_call_count": judge.api_call_count,
                }
            )

    n = len(cases) or 1
    total_tokens = total_prompt_tokens + total_completion_tokens
    return SuiteResult(
        suite_id="pointwise_suite",
        total_cases=len(cases),
        mode="pointwise",
        provider=judge.provider,
        provider_mode=judge.provider_mode,
        api_call_count=judge.api_call_count,
        pass_rate=round(pass_count / n, 4),
        mean_score=round(_mean(scores), 4) if scores else None,
        per_criterion_mean={k: round(_mean(v), 4) for k, v in per_criterion.items()},
        total_tokens=total_tokens,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        judged_cases=[],
    )


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token).

    Used only for the mock provider, which makes no real API calls.  Real
    providers report token usage in their response ``usage`` block.
    """
    return max(1, len(text) // 4)


# Clearly-labeled pricing assumptions (per 1,000 tokens), used only to derive
# an *estimated* cost for reporting.  These are illustrative estimates, not
# provider quotations.
INPUT_COST_PER_1K_TOKENS = 0.0015
OUTPUT_COST_PER_1K_TOKENS = 0.002


def _prompt_text_for(case: dict) -> str:
    """Approximate the text the judge would see for a pointwise case."""
    parts = []
    if case.get("system_prompt"):
        parts.append(case["system_prompt"])
    parts.append(case.get("input", ""))
    parts.append(case.get("model_output", ""))
    if case.get("expected_output"):
        parts.append(case["expected_output"])
    return "\n".join(parts)


def _ab_prompt_text_for(case: dict) -> str:
    parts = []
    if case.get("system_prompt"):
        parts.append(case["system_prompt"])
    parts.append(case.get("input", ""))
    parts.append(case.get("output_a", ""))
    parts.append(case.get("output_b", ""))
    if case.get("expected_output"):
        parts.append(case["expected_output"])
    return "\n".join(parts)


def run_pairwise(
    cases: List[dict], judge: LLMJudge, logger: JsonlAuditLogger
) -> SuiteResult:
    engine = PairwiseEngine(judge)
    wins_a = wins_b = ties = inconclusive = 0
    flips = disagreements = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for raw in cases:
        case = ABTestCase(**raw)
        result = engine.evaluate(case)
        w = result.mapped_winner
        if w == "A":
            wins_a += 1
        elif w == "B":
            wins_b += 1
        elif w == "tie":
            ties += 1
        else:
            inconclusive += 1
        if result.position_flip:
            flips += 1
        if not result.agreement:
            disagreements += 1
        # Token estimates: two judge calls (forward + reverse) per case.
        prompt_text = _ab_prompt_text_for(raw)
        prompt_tokens = _estimate_tokens(prompt_text) * 2
        completion_tokens = _estimate_tokens(
            json.dumps(result.forward.model_dump())
        ) + _estimate_tokens(json.dumps(result.reverse.model_dump()))
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        logger.log(
            {
                "type": "pairwise",
                "case_id": case.case_id,
                "model": judge.model,
                "provider": judge.provider,
                "provider_mode": judge.provider_mode,
                "api_call_count": judge.api_call_count,
                "forward": result.forward.model_dump(),
                "reverse": result.reverse.model_dump(),
                "mapped_winner": result.mapped_winner,
                "agreement": result.agreement,
                "position_flip": result.position_flip,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
        )

    n = len(cases) or 1
    total_tokens = total_prompt_tokens + total_completion_tokens
    return SuiteResult(
        suite_id="pairwise_suite",
        total_cases=len(cases),
        mode="pairwise",
        provider=judge.provider,
        provider_mode=judge.provider_mode,
        api_call_count=judge.api_call_count,
        win_rate_a=round(wins_a / n, 4),
        win_rate_b=round(wins_b / n, 4),
        tie_rate=round(ties / n, 4),
        position_flip_rate=round(flips / n, 4),
        total_tokens=total_tokens,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        judged_cases=[],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM-as-judge evaluation suite")
    parser.add_argument("suite", help="Path to JSON/YAML test suite")
    parser.add_argument(
        "--mode", choices=["pointwise", "pairwise"], default="pointwise"
    )
    parser.add_argument("--provider", default="mock", help="mock | openai_compatible")
    parser.add_argument("--model", default="mock-judge")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--out", default="judge/results")
    args = parser.parse_args()

    cases = load_suite(args.suite)
    if isinstance(cases, dict):
        cases = cases.get("cases", [])
    # Prefer environment variable for API key; never accept via CLI.
    api_key = os.environ.get("JUDGE_API_KEY")
    judge = build_judge(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
    )
    logger = JsonlAuditLogger(os.path.join(args.out, "audit.jsonl"))

    if args.mode == "pointwise":
        result = run_pointwise(cases, judge, logger)
    else:
        result = run_pairwise(cases, judge, logger)

    os.makedirs(args.out, exist_ok=True)
    rep = report.build_report(result)
    rep["total_tokens"] = result.total_tokens
    if result.total_tokens:
        # Blended estimate using the per-1K assumptions above; weighted equally
        # between input and output when the split is unknown.
        blended = (INPUT_COST_PER_1K_TOKENS + OUTPUT_COST_PER_1K_TOKENS) / 2.0
        rep["estimated_cost_usd"] = round(result.total_tokens / 1000.0 * blended, 6)
    else:
        rep["estimated_cost_usd"] = None
    base = os.path.join(args.out, "report")
    report.write_both(rep, base)

    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
