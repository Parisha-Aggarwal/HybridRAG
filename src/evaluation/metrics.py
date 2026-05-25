"""
All evaluation metrics for the RAG system.

METRICS EXPLAINED:
──────────────────────────────────────────────────────────────────────────────

1. HIT RATE (also called Recall@K — binary version)
   "Did the correct document appear anywhere in the top-K results?"
   
   Formula: hit_rate = (number of queries where correct doc is in top-K) / total_queries
   
   Example:
     Query: "what is backpropagation?"
     Correct doc: "ml_intro.txt"
     Retrieved top-5: [ml_intro.txt, ml_intro.txt, ml_intro.txt, ml_intro.txt, ml_intro.txt]
     Hit = True ✓
     
     Query: "what is BERT?"
     Correct doc: "ml_intro.txt"
     Retrieved top-5: [other.txt, other.txt, other.txt, other.txt, other.txt]
     Hit = False ✗

   Why it matters: If hit rate is 0.60, your retrieval is missing the relevant
   document entirely for 40% of queries — no amount of reranking can fix this.

2. RECALL@K
   "What fraction of ALL relevant documents appeared in the top-K?"
   
   Formula: recall@K = |relevant ∩ retrieved_top_k| / |relevant|
   
   When you have multiple relevant docs per query this differs from hit rate.
   For single-document QA (our case), recall@K = hit rate.
   Keeping them separate makes the framework extensible.

3. MRR (Mean Reciprocal Rank)
   "On average, at what position does the first relevant document appear?"
   
   Formula: MRR = mean(1 / rank_of_first_relevant_doc)
   
   Example:
     Query 1: relevant doc at rank 1 → 1/1 = 1.00
     Query 2: relevant doc at rank 3 → 1/3 = 0.33
     Query 3: relevant doc at rank 5 → 1/5 = 0.20
     MRR = (1.00 + 0.33 + 0.20) / 3 = 0.51
   
   Why it matters: Hit rate doesn't care if the doc is at rank 1 or rank 10.
   MRR penalizes retrieval that finds the right doc but buries it.

4. FAITHFULNESS (hallucination proxy)
   "Does the answer only use information from the retrieved chunks?"
   
   We use a simple word-overlap proxy:
     faithfulness = overlap_words(answer, context) / total_words_in_answer
   
   A perfect score (1.0) means every word in the answer appears in the context.
   Low score suggests the model invented content not present in the chunks.
   
   Limitation: This is a rough proxy. Production systems use NLI models
   (Natural Language Inference) to check if each answer sentence is entailed
   by the context. The ragas library does this properly. We implement the
   proxy here to keep things laptop-friendly.

5. LATENCY
   Wall-clock time in milliseconds for the full pipeline:
   embed → retrieve → rerank → generate
   Measured with time.perf_counter() for precision.

──────────────────────────────────────────────────────────────────────────────
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Set


@dataclass
class SingleResult:
    """
    Evaluation result for one query.
    Stores everything so you can drill into individual failures.
    """
    question: str
    expected_doc_ids: List[str]          # ground truth: which docs should be retrieved
    retrieved_doc_ids: List[str]         # what the system actually retrieved
    answer: str                          # LLM-generated answer
    expected_answer: str                 # ground truth answer

    # Retrieval metrics
    hit: bool                            # True if any expected doc was retrieved
    recall_at_k: float                   # fraction of expected docs retrieved
    mrr: float                           # reciprocal rank of first relevant doc

    # Quality metrics
    faithfulness: float                  # answer grounded in context (0–1)
    answer_similarity: float             # rough similarity to expected answer (0–1)

    # Timing
    latency_ms: float


@dataclass
class EvalSummary:
    """
    Aggregated metrics across all queries.
    This is what goes in your README comparison table.
    """
    config_name: str                     # e.g. "hybrid+rerank", "dense_only"
    num_queries: int

    # Retrieval
    hit_rate: float
    recall_at_k: float
    mrr: float

    # Quality
    mean_faithfulness: float
    mean_answer_similarity: float

    # Performance
    mean_latency_ms: float
    p95_latency_ms: float                # 95th percentile — captures worst cases

    individual_results: List[SingleResult] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"Config: {self.config_name}\n"
            f"  Queries:         {self.num_queries}\n"
            f"  Hit Rate:        {self.hit_rate:.3f}  ({self.hit_rate*100:.1f}%)\n"
            f"  Recall@K:        {self.recall_at_k:.3f}\n"
            f"  MRR:             {self.mrr:.3f}\n"
            f"  Faithfulness:    {self.mean_faithfulness:.3f}\n"
            f"  Ans. Similarity: {self.mean_answer_similarity:.3f}\n"
            f"  Mean Latency:    {self.mean_latency_ms:.1f}ms\n"
            f"  P95 Latency:     {self.p95_latency_ms:.1f}ms\n"
        )


# ── Individual metric functions ─────────────────────────────────

def compute_hit(
    expected_doc_ids: List[str],
    retrieved_doc_ids: List[str],
) -> bool:
    """True if at least one expected doc appears in retrieved list."""
    return bool(set(expected_doc_ids) & set(retrieved_doc_ids))


def compute_recall_at_k(
    expected_doc_ids: List[str],
    retrieved_doc_ids: List[str],
) -> float:
    """Fraction of expected docs found in retrieved list."""
    if not expected_doc_ids:
        return 0.0
    found = len(set(expected_doc_ids) & set(retrieved_doc_ids))
    return found / len(expected_doc_ids)


def compute_mrr(
    expected_doc_ids: List[str],
    retrieved_doc_ids: List[str],
) -> float:
    """
    Reciprocal rank of the first relevant document.
    Returns 0.0 if no relevant doc found.
    """
    expected_set = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def compute_faithfulness(answer: str, context_chunks: List[str]) -> float:
    """
    Word-overlap proxy for faithfulness.

    How it works:
      1. Tokenize the answer into words (lowercase, no punctuation)
      2. Build a set of all words in the context chunks
      3. Count how many answer words appear in the context
      4. Return that fraction

    Score of 1.0 → every answer word came from context (fully grounded)
    Score of 0.3 → 70% of answer words don't appear in context (suspicious)

    Note: Stop words like "the", "is", "a" inflate the score artificially.
    A production system would remove stop words or use an NLI model instead.
    This proxy is good enough for comparison purposes.
    """
    import re

    def tokenize(text: str) -> Set[str]:
        # lowercase, remove punctuation, split on whitespace
        text = re.sub(r"[^\w\s]", "", text.lower())
        return set(text.split())

    answer_words = tokenize(answer)
    if not answer_words:
        return 0.0

    context_words = set()
    for chunk in context_chunks:
        context_words |= tokenize(chunk)

    overlap = answer_words & context_words
    return len(overlap) / len(answer_words)


def compute_answer_similarity(generated: str, expected: str) -> float:
    """
    Simple word-overlap similarity between generated and expected answer.

    This is NOT semantic similarity — it's a rough proxy based on shared
    vocabulary. Two answers can be semantically identical but score poorly
    if they use different words ("gradient descent" vs "weight update").

    For a stronger metric, embed both answers and compute cosine similarity.
    We keep this simple to avoid extra model inference during evaluation.
    """
    import re

    def tokenize(text: str) -> Set[str]:
        text = re.sub(r"[^\w\s]", "", text.lower())
        return set(text.split())

    gen_words = tokenize(generated)
    exp_words = tokenize(expected)

    if not gen_words or not exp_words:
        return 0.0

    # Jaccard similarity: |intersection| / |union|
    intersection = gen_words & exp_words
    union = gen_words | exp_words
    return len(intersection) / len(union)


def aggregate(
    results: List[SingleResult],
    config_name: str,
) -> EvalSummary:
    """Turn a list of SingleResult into an EvalSummary."""
    import numpy as np

    n = len(results)
    if n == 0:
        return EvalSummary(
            config_name=config_name, num_queries=0,
            hit_rate=0, recall_at_k=0, mrr=0,
            mean_faithfulness=0, mean_answer_similarity=0,
            mean_latency_ms=0, p95_latency_ms=0,
        )

    latencies = sorted(r.latency_ms for r in results)
    p95_idx = int(0.95 * n)

    return EvalSummary(
        config_name=config_name,
        num_queries=n,
        hit_rate=sum(r.hit for r in results) / n,
        recall_at_k=sum(r.recall_at_k for r in results) / n,
        mrr=sum(r.mrr for r in results) / n,
        mean_faithfulness=sum(r.faithfulness for r in results) / n,
        mean_answer_similarity=sum(r.answer_similarity for r in results) / n,
        mean_latency_ms=sum(r.latency_ms for r in results) / n,
        p95_latency_ms=latencies[min(p95_idx, n - 1)],
        individual_results=results,
    )