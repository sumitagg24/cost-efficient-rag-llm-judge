"""Unit tests for retrieval evaluation metrics."""

from __future__ import annotations

from rag.evaluation.metrics import aggregate, compute_query_metrics


def test_perfect_retrieval():
    m = compute_query_metrics("q", ["a", "b"], ["a", "b", "c"], k=3)
    assert m.recall == 1.0
    assert m.hit_rate == 1.0
    assert m.mrr == 1.0
    assert m.context_precision == round(2 / 3, 4)


def test_mrr_rank():
    # First relevant at rank 3.
    m = compute_query_metrics("q", ["c"], ["a", "b", "c"], k=3)
    assert m.mrr == round(1 / 3, 4)


def test_no_relevant_no_retrieved():
    m = compute_query_metrics("q", [], [], k=5)
    assert m.recall == 1.0
    assert m.hit_rate == 0.0


def test_ndcg_zero_when_no_relevant_retrieved():
    m = compute_query_metrics("q", ["a"], ["b", "c"], k=2)
    assert m.ndcg == 0.0


def test_aggregate():
    ms = [
        compute_query_metrics("q1", ["a"], ["a"], k=1),
        compute_query_metrics("q2", ["b"], ["c"], k=1),
    ]
    agg = aggregate(ms)
    assert agg["hit_rate"] == 0.5
    assert agg["recall"] == 0.5
