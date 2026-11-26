"""Retrieval evaluation metrics: Recall@K, Hit Rate@K, MRR, nDCG@K, Context Precision.

All metrics are computed against *manually curated* relevance labels.  The
labels connect each question to the set of relevant chunk ids; they are never
derived from model-generated retrieval results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class QueryMetrics:
    question: str
    relevant_ids: List[str]
    retrieved_ids: List[str]
    recall: float
    hit_rate: float
    mrr: float
    ndcg: float
    context_precision: float


def _dcg(scores: List[float], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(scores[:k]):
        total += rel / np.log2(i + 2)  # position i+1 -> log2(i+2)
    return float(total)


def _idcg(n_relevant: int, k: int) -> float:
    scores = [1.0] * min(n_relevant, k)
    return _dcg(scores, k) if scores else 0.0


def compute_query_metrics(
    question: str,
    relevant_ids: List[str],
    retrieved_ids: List[str],
    k: int,
) -> QueryMetrics:
    """Compute all retrieval metrics for a single question.

    Parameters
    ----------
    relevant_ids:
        Manually curated ground-truth chunk ids for the question.
    retrieved_ids:
        Chunk ids returned by the retriever, in rank order.
    k:
        Cutoff for @K metrics.
    """
    relevant_set = set(relevant_ids)
    retrieved_top_k = list(retrieved_ids)[:k]
    retrieved_set = set(retrieved_top_k)

    # Recall@K = fraction of relevant chunks recovered in top-K.
    if relevant_set:
        recall = len(retrieved_set & relevant_set) / len(relevant_set)
    else:
        # No ground truth: define recall as 1.0 only if nothing was retrieved.
        recall = 1.0 if not retrieved_set else 0.0

    # Hit Rate@K = at least one relevant chunk in top-K.
    hit_rate = 1.0 if (retrieved_set & relevant_set) else 0.0

    # MRR = reciprocal rank of the first relevant chunk.
    mrr = 0.0
    for rank, chunk_id in enumerate(retrieved_top_k, start=1):
        if chunk_id in relevant_set:
            mrr = 1.0 / rank
            break

    # nDCG@K with binary relevance.
    relevance_scores = [1.0 if cid in relevant_set else 0.0 for cid in retrieved_top_k]
    dcg = _dcg(relevance_scores, k)
    ideal = _idcg(len(relevant_set), k)
    ndcg = dcg / ideal if ideal > 0 else 0.0

    # Context Precision = fraction of retrieved chunks that are relevant.
    context_precision = (
        len(retrieved_set & relevant_set) / len(retrieved_top_k)
        if retrieved_top_k
        else 0.0
    )

    return QueryMetrics(
        question=question,
        relevant_ids=list(relevant_ids),
        retrieved_ids=retrieved_top_k,
        recall=round(recall, 4),
        hit_rate=round(hit_rate, 4),
        mrr=round(mrr, 4),
        ndcg=round(ndcg, 4),
        context_precision=round(context_precision, 4),
    )


def aggregate(metrics_list: List[QueryMetrics]) -> Dict[str, float]:
    """Macro-average metrics across queries."""
    if not metrics_list:
        return {}
    keys = ["recall", "hit_rate", "mrr", "ndcg", "context_precision"]
    return {
        key: round(sum(getattr(m, key) for m in metrics_list) / len(metrics_list), 4)
        for key in keys
    }


__all__ = ["compute_query_metrics", "aggregate", "QueryMetrics"]
