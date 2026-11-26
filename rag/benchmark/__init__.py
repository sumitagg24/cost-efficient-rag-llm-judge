"""Latency and cost benchmarks."""

from rag.benchmark.latency import run as run_latency
from rag.benchmark.cost import compare as compare_cost

__all__ = ["run_latency", "compare_cost"]
