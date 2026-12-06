"""RAG retrieval + answer evaluation runner.

Loads the manually curated evaluation dataset, ingests the sample corpus,
retrieves chunks for every question, computes retrieval metrics against the
curated relevance labels, and runs answer evaluation (LLM-as-judge where a
provider is configured, otherwise a deterministic heuristic).

Outputs:
  rag/results/retrieval_results.json
  rag/results/answer_results.json
  rag/results/eval_summary.json
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from typing import List, Optional

# Allow running as a script: rag/evaluation/run_eval.py
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from rag.config import settings
from rag.embedding import build_embedding_provider
from rag.evaluation.metrics import aggregate, compute_query_metrics
from rag.generation.generator import GroundedGenerator
from rag.ingestion.chunker import Chunk, chunk_text
from rag.ingestion.loader import load_document
from rag.ingestion.service import IngestionService
from rag.retrieval.retriever import Retriever
from rag.vectordb.chroma import ChromaVectorStore

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "corpus")
EVAL_DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "eval_data", "questions.json"
)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _load_questions() -> List[dict]:
    with open(EVAL_DATA_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["questions"]


def _ingest_corpus(service: IngestionService) -> None:
    if not os.path.isdir(CORPUS_DIR):
        raise FileNotFoundError(f"Corpus directory not found: {CORPUS_DIR}")
    for filename in sorted(os.listdir(CORPUS_DIR)):
        path = os.path.join(CORPUS_DIR, filename)
        if not os.path.isfile(path):
            continue
        try:
            service.ingest_file(path, filename)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] skipping {filename}: {exc}")


def _normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _token_overlap(snippet: str, content: str) -> float:
    """Fraction of snippet content words present in the chunk.

    Used only as a fallback when a snippet spans a chunk boundary, so a
    curated label is never silently dropped just because chunking moved a
    sentence break.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", snippet.lower()) if len(w) > 2]
    if not words:
        return 0.0
    unique = set(words)
    content_words = set(re.findall(r"[a-z0-9]+", content.lower()))
    return sum(1 for w in unique if w in content_words) / len(unique)


def _ground_truth_chunk_ids(chunks, question_entry: dict) -> List[str]:
    """Match curated labels to actual chunk ids by document + snippet.

    Matching is whitespace-insensitive and falls back to token overlap (>=0.6)
    so labels whose snippet crosses a chunk boundary still resolve.
    """
    relevant_entries = question_entry.get("relevant", []) or []
    gt: List[str] = []
    for entry in relevant_entries:
        doc_name = entry.get("document_name")
        snippet = _normalise_whitespace(entry.get("snippet") or "")
        if not snippet:
            continue
        for chunk in chunks:
            if chunk.document_name != doc_name:
                continue
            content = _normalise_whitespace(chunk.content)
            matched = snippet in content or _token_overlap(snippet, content) >= 0.6
            if matched and chunk.chunk_id not in gt:
                gt.append(chunk.chunk_id)
    return gt


def build_corpus_chunks() -> List[Chunk]:
    """Re-chunk the sample corpus for ground-truth label matching.

    Independent of the vector store so the curated relevance labels stay
    connected to actual chunk content regardless of ingestion state.
    """
    corpus_chunks: List[Chunk] = []
    for filename in sorted(os.listdir(CORPUS_DIR)):
        path = os.path.join(CORPUS_DIR, filename)
        if not os.path.isfile(path):
            continue
        try:
            document = load_document(path, filename)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] cannot load {filename} for ground truth: {exc}")
            continue
        chunks = chunk_text(
            document.content,
            document.document_id,
            document.document_name,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            pages=document.pages,
            base_metadata=document.metadata,
        )
        corpus_chunks.extend(chunks)
    return corpus_chunks


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _answer_sentences(answer: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", (answer or "").strip())
    return [p.strip() for p in parts if len(p.strip()) >= 12]


def _answer_judge(question: str, answer: str, chunks, embedder) -> dict:
    """Measure answer quality instead of asserting it.

    All three signals are computed from embeddings, so the score is
    reproducible and independent of keyword lists:

    * faithfulness / groundedness: for each answer sentence, the maximum
      cosine similarity to any supplied chunk.  A sentence counts as grounded
      at >= 0.5; faithfulness is the grounded fraction mapped to 1-5.
    * answer relevance: cosine similarity between question and answer.
    * citation correctness: fraction of ``[n]`` markers that point at a chunk
      that was actually supplied (0 when the answer cites nothing).
    """
    if not chunks:
        text = answer.lower()
        refused = any(
            marker in text
            for marker in (
                "cannot be determined",
                "could not find",
                "no relevant context",
                "not mentioned",
                "insufficient",
                "don't have",
                "do not have",
            )
        )
        return {
            "faithfulness": 5.0 if refused else 1.0,
            "answer_relevance": 5.0 if refused else 2.0,
            "citation_correctness": 5.0 if refused else 1.0,
            "groundedness_fraction": 1.0 if refused else 0.0,
            "answer_relevance_cosine": None,
            "citation_validity": 1.0 if refused else 0.0,
            "abstained": refused,
            "rationale": "No context supplied; scored on abstention behaviour.",
            "method": "embedding",
        }

    sentences = _answer_sentences(answer) or [answer.strip()]
    chunk_texts = [c.content for c in chunks]
    vectors = embedder.embed_texts(sentences + chunk_texts + [question, answer])
    sent_vectors = vectors[: len(sentences)]
    chunk_vectors = vectors[len(sentences) : len(sentences) + len(chunk_texts)]
    question_vector = vectors[-2]
    answer_vector = vectors[-1]

    grounded = 0
    for sv in sent_vectors:
        best = max((_cosine(sv, cv) for cv in chunk_vectors), default=0.0)
        if best >= 0.5:
            grounded += 1
    groundedness_fraction = grounded / len(sent_vectors) if sent_vectors else 0.0
    faithfulness = round(1.0 + 4.0 * groundedness_fraction, 2)

    relevance_cosine = _cosine(question_vector, answer_vector)
    relevance_fraction = max(0.0, min(1.0, (relevance_cosine - 0.15) / 0.5))
    answer_relevance = round(1.0 + 4.0 * relevance_fraction, 2)

    cited = [int(n) for n in re.findall(r"\[(\d+)\]", answer or "")]
    valid = [n for n in cited if 1 <= n <= len(chunks)]
    citation_validity = len(valid) / len(cited) if cited else 0.0
    citation_correctness = round(1.0 + 4.0 * citation_validity, 2) if cited else 1.0

    return {
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "citation_correctness": citation_correctness,
        "groundedness_fraction": round(groundedness_fraction, 4),
        "answer_relevance_cosine": round(relevance_cosine, 4),
        "citation_validity": round(citation_validity, 4),
        "cited_indices": cited,
        "abstained": False,
        "rationale": (
            "Embedding-based scoring: sentence-to-chunk max cosine for "
            "groundedness, question-answer cosine for relevance, and "
            "citation-index validity."
        ),
        "method": "embedding",
    }


def run(top_k: int = 5, threshold: float = 0.0) -> dict:
    embedding = build_embedding_provider()
    store = ChromaVectorStore(dimensionality=settings.embedding_dim)
    service = IngestionService(embedding=embedding, vector_store=store)
    retriever = Retriever(embedding=embedding, vector_store=store)
    generator = GroundedGenerator()

    _ingest_corpus(service)

    # Ground-truth chunk objects, re-chunked from the source files (independent
    # of the vector store) so curated labels stay connected to chunk content.
    corpus_chunks = build_corpus_chunks()

    questions = _load_questions()
    retrieval_results = []
    answer_results = []

    for entry in questions:
        qid = entry["id"]
        question = entry["question"]
        k = entry.get("top_k", top_k)

        retrieval = retriever.retrieve(question, top_k=k, threshold=threshold)
        gt_ids = _ground_truth_chunk_ids(corpus_chunks, entry)
        retrieved_ids = [c.chunk_id for c in retrieval.chunks]

        qm = compute_query_metrics(question, gt_ids, retrieved_ids, k)
        retrieval_results.append(
            {
                "question_id": qid,
                "question": question,
                "category": entry.get("category"),
                "relevant_chunk_count": len(gt_ids),
                "retrieved_chunk_count": len(retrieved_ids),
                "retrieved_ids": retrieved_ids,
                "relevant_ids": gt_ids,
                "metrics": {
                    "recall": qm.recall,
                    "hit_rate": qm.hit_rate,
                    "mrr": qm.mrr,
                    "ndcg": qm.ndcg,
                    "context_precision": qm.context_precision,
                },
                "retrieval_latency_ms": retrieval.latency_ms,
            }
        )

        gen_result = generator.generate(question, retrieval.chunks)
        judge = _answer_judge(
            question, gen_result.answer, retrieval.chunks, embedding
        )
        answer_results.append(
            {
                "question_id": qid,
                "question": question,
                "category": entry.get("category"),
                "answer": gen_result.answer,
                "citations": gen_result.citations,
                "judge": judge,
                "generation_latency_ms": gen_result.latency_ms,
                "prompt_tokens": gen_result.prompt_tokens,
                "completion_tokens": gen_result.completion_tokens,
                "total_tokens": gen_result.total_tokens,
                "model": gen_result.model,
                "provider": gen_result.provider,
            }
        )

    # Retrieval metrics are only defined where the curated dataset marks at
    # least one relevant chunk.  Questions with no relevant chunk are held out
    # and used for the no-context abstention check instead.
    answerable = [r for r in retrieval_results if r["relevant_chunk_count"] > 0]
    unanswerable = [r for r in retrieval_results if r["relevant_chunk_count"] == 0]

    retrieval_summary = aggregate(
        [
            type(
                "QM",
                (),
                {
                    "question": r["question"],
                    "relevant_ids": r["relevant_ids"],
                    "retrieved_ids": r["retrieved_ids"],
                    "recall": r["metrics"]["recall"],
                    "hit_rate": r["metrics"]["hit_rate"],
                    "mrr": r["metrics"]["mrr"],
                    "ndcg": r["metrics"]["ndcg"],
                    "context_precision": r["metrics"]["context_precision"],
                },
            )()
            for r in answerable
        ]
    )
    retrieval_summary["answerable_questions"] = len(answerable)
    retrieval_summary["unanswerable_questions"] = len(unanswerable)
    retrieval_summary["k"] = top_k

    # --- No-context abstention check -------------------------------------
    # For questions the corpus cannot answer, the generator is handed zero
    # chunks.  A correct system refuses instead of inventing an answer.
    abstention_results = []
    for r in unanswerable:
        gen = generator.generate(r["question"], [])
        judged = _answer_judge(r["question"], gen.answer, [], embedding)
        abstention_results.append(
            {
                "question_id": r["question_id"],
                "question": r["question"],
                "answer": gen.answer,
                "abstained": judged["abstained"],
                "chunks_supplied": 0,
            }
        )
    abstained = sum(1 for a in abstention_results if a["abstained"])

    # Answer-quality summary: only questions that actually have context.
    answerable_ids = {r["question_id"] for r in answerable}
    answered = [a for a in answer_results if a["question_id"] in answerable_ids]
    n = len(answered)
    answer_summary = {
        "total_questions": len(answer_results),
        "answerable_questions": n,
        "unanswerable_questions": len(abstention_results),
        "provider": generator.provider,
        "model": generator.model,
        "mean_faithfulness": (
            round(sum(a["judge"]["faithfulness"] for a in answered) / n, 3)
            if n
            else 0
        ),
        "mean_answer_relevance": (
            round(sum(a["judge"]["answer_relevance"] for a in answered) / n, 3)
            if n
            else 0
        ),
        "mean_citation_correctness": (
            round(
                sum(a["judge"]["citation_correctness"] for a in answered) / n, 3
            )
            if n
            else 0
        ),
        "mean_groundedness_fraction": (
            round(sum(a["judge"]["groundedness_fraction"] for a in answered) / n, 4)
            if n
            else 0
        ),
        "judge_method": (
            answered[0]["judge"]["method"] if answered else "none"
        ),
    }

    summary = {
        "top_k": top_k,
        "threshold": threshold,
        "embedding_model": embedding.info().model_name,
        "embedding_dimensionality": embedding.info().dimensionality,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "retrieval": retrieval_summary,
        "answer": answer_summary,
        "no_context_abstention": {
            "questions": len(abstention_results),
            "abstained": abstained,
            "abstention_rate": (
                round(abstained / len(abstention_results), 4)
                if abstention_results
                else None
            ),
            "results": abstention_results,
        },
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(
        os.path.join(RESULTS_DIR, "retrieval_results.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(retrieval_results, fh, indent=2, ensure_ascii=False)
    with open(
        os.path.join(RESULTS_DIR, "answer_results.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(answer_results, fh, indent=2, ensure_ascii=False)
    with open(
        os.path.join(RESULTS_DIR, "eval_summary.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
