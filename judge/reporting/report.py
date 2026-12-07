"""Suite-level report generation: machine-readable JSON and human-readable Markdown."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

from judge.schemas import SuiteResult


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_report(result: SuiteResult) -> Dict[str, Any]:
    report = {
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "suite_id": result.suite_id,
        "mode": result.mode,
        "provider": result.provider,
        "provider_mode": result.provider_mode,
        "api_call_count": result.api_call_count,
        "total_cases": result.total_cases,
        "pass_rate": result.pass_rate,
        "mean_score": result.mean_score,
        "per_criterion_mean_score": result.per_criterion_mean,
        "win_rate_a": result.win_rate_a,
        "win_rate_b": result.win_rate_b,
        "tie_rate": result.tie_rate,
        "position_flip_rate": result.position_flip_rate,
        "test_retest_agreement": result.test_retest_agreement,
        "adversarial_failure_rate": result.adversarial_failure_rate,
        "total_tokens": result.total_tokens,
        "estimated_cost_usd": result.estimated_cost_usd,
    }
    return report


def write_json(report: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)


def write_markdown(report: Dict[str, Any], path: str) -> None:
    lines = [
        f"# Evaluation Report: {report.get('suite_id')}",
        f"Generated: {report.get('report_generated_at')}",
        "",
        "## Summary",
        f"- Mode: {report.get('mode')}",
        f"- Total cases: {report.get('total_cases')}",
        f"- Pass rate: {report.get('pass_rate')}",
        f"- Mean score: {report.get('mean_score')}",
        f"- Win rate A: {report.get('win_rate_a')}",
        f"- Win rate B: {report.get('win_rate_b')}",
        f"- Tie rate: {report.get('tie_rate')}",
        f"- Position flip rate: {report.get('position_flip_rate')}",
        f"- Test-retest agreement: {report.get('test_retest_agreement')}",
        f"- Adversarial failure rate: {report.get('adversarial_failure_rate')}",
        f"- Total tokens: {report.get('total_tokens')}",
        f"- Estimated cost (USD): {report.get('estimated_cost_usd')}",
        "",
        "## Per-criterion mean score",
    ]
    for crit, score in (report.get("per_criterion_mean_score") or {}).items():
        lines.append(f"- {crit}: {score}")
    lines.append("")
    lines.append("## Notes")
    lines.append("All scores produced by an LLM judge (mock or configured provider).")
    lines.append("Credentials are never logged.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def write_both(report: Dict[str, Any], base_path: str) -> None:
    write_json(report, base_path + ".json")
    write_markdown(report, base_path + ".md")


__all__ = ["build_report", "write_json", "write_markdown", "write_both"]
