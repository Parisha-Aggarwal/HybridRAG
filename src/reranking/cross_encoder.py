"""
src/reranking/cross_encoder.py
-------------------------------
The reranker: takes the top-K hybrid results and re-scores them
using a cross-encoder model, returning the top-N best chunks.

─────────────────────────────────────────────────────
WHY A CROSS-ENCODER IS MORE ACCURATE THAN DENSE SEARCH
─────────────────────────────────────────────────────

Dense search (Chroma) uses a BI-ENCODER:
  step 1: embed the query  → one vector (done once)
  step 2: embed each chunk → one vector (done at ingest time)
  step 3: cosine similarity between query vec and chunk vec

  The problem: the model never sees the query and chunk TOGETHER.
  It produces independent embeddings, so subtle relationships
  between the query and the passage are missed.

  Example:
    query: "what causes the sky to be blue?"
    chunk: "Rayleigh scattering disperses shorter wavelengths more."
    
    The bi-encoder maps both to vectors separately.
    It might score this as 0.71 (decent but not top-ranked).

CROSS-ENCODER:
  step 1: feed [query + chunk] TOGETHER as one input
  step 2: model reads both jointly → outputs a single relevance score

  The model sees: "what causes the sky to be blue? [SEP]
                   Rayleigh scattering disperses shorter wavelengths more."
  
  It understands the relationship between question and answer,
  not just the similarity of two independent vectors.
  This chunk would score very high — correctly.

WHY WE DON'T USE THE CROSS-ENCODER FOR ALL CHUNKS:
  A cross-encoder needs one forward pass per (query, chunk) pair.
  If you have 100,000 chunks → 100,000 inference calls per query.
  That would take minutes. Completely unusable.

  Solution: Two-stage pipeline
    Stage 1: Chroma + BM25 quickly find top-K candidates (fast, approximate)
    Stage 2: Cross-encoder precisely re-ranks just those K candidates (slow, accurate)

  This is exactly how Google, Bing, and every serious search engine works:
    - Stage 1 (retrieval): fast approximate matching, returns hundreds of candidates
    - Stage 2 (ranking):   slower precise model, re-scores and orders them

MODEL CHOICE: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Trained on MS MARCO (Microsoft MAchine Reading COmprehension) — 1M+ QA pairs
  - "MiniLM" = distilled, small, fast — ideal for a laptop
  - Only ~80MB download, runs on CPU in ~100-200ms for 10 pairs
  - If you want higher quality later: cross-encoder/ms-marco-electra-base (~400MB)
"""

from dataclasses import dataclass
from typing import List, Optional

from src.retrieval.hybrid import HybridResult


@dataclass
class RankedResult:
    """
    A chunk after reranking. Wraps the original HybridResult and adds
    the cross-encoder score and final rank.

    We keep ALL the original scores (dense, sparse, rrf) for transparency —
    the UI shows users exactly how the ranking changed from retrieval to reranking.
    """
    # Original retrieval result (has chunk, rrf_score, dense_score, sparse_score)
    retrieved: HybridResult

    # The cross-encoder's relevance score (higher = more relevant)
    # Typically in range [-10, 10] — not a probability, just a raw logit
    rerank_score: float

    # Final position after reranking (1 = most relevant)
    final_rank: int

    # Convenient shortcuts so callers don't need to do result.retrieved.chunk
    @property
    def chunk(self):
        return self.retrieved.chunk

    @property
    def rrf_score(self):
        return self.retrieved.rrf_score

    @property
    def dense_score(self):
        return self.retrieved.dense_score

    @property
    def sparse_score(self):
        return self.retrieved.sparse_score

    @property
    def dense_rank(self):
        return self.retrieved.dense_rank

    @property
    def sparse_rank(self):
        return self.retrieved.sparse_rank


class CrossEncoderReranker:
    """
    Re-ranks a list of HybridResults using a cross-encoder model.

    Typical usage in the pipeline:
        hybrid_results = retriever.retrieve(query, query_embedding, top_k=10)
        ranked_results = reranker.rerank(query, hybrid_results, top_n=4)
        answer = llm.generate(query, ranked_results)
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Args:
            model_name: HuggingFace model ID for the cross-encoder.
                        ms-marco-MiniLM-L-6-v2 is the best balance of
                        speed and quality for a laptop.
        """
        self._model = None
        self._model_name = model_name

    @property
    def model(self):
        """
        Lazy loading: don't load the model until the first rerank() call.
        This keeps server startup fast even if reranking isn't used immediately.
        """
        if self._model is None:
            from sentence_transformers.cross_encoder import CrossEncoder
            print(f"[Reranker] Loading '{self._model_name}'... (~80MB, first time only)")
            # max_length=512: truncate very long chunks to fit the model's context window
            self._model = CrossEncoder(self._model_name, max_length=512)
            print("[Reranker] Ready.")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[HybridResult],
        top_n: int = 4,
    ) -> List[RankedResult]:
        """
        Re-score and re-rank the candidate chunks using the cross-encoder.

        Args:
            query:      The user's original question (raw string)
            candidates: Top-K chunks from hybrid retrieval (HybridResult objects)
            top_n:      How many to return after reranking

        Returns:
            List of RankedResult, sorted by rerank_score descending, length = top_n
        """
        if not candidates:
            return []

        # Build (query, passage) pairs — the cross-encoder expects exactly this format
        # Each pair is fed together through the model as one sequence
        pairs = [(query, candidate.chunk.text) for candidate in candidates]

        # Run inference — returns a numpy array of scores, one per pair
        # show_progress_bar=False keeps the output clean
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Zip candidates with their scores and sort descending
        scored = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )

        # Build RankedResult objects for top_n results
        results = []
        for rank, (candidate, score) in enumerate(scored[:top_n], start=1):
            results.append(RankedResult(
                retrieved=candidate,
                rerank_score=round(float(score), 4),
                final_rank=rank,
            ))

        return results

    def rerank_with_diagnostics(
        self,
        query: str,
        candidates: List[HybridResult],
        top_n: int = 4,
    ) -> dict:
        """
        Same as rerank() but also returns diagnostic info showing how
        reranking changed the order. Useful for the evaluation phase.

        Returns a dict with:
            results:          List[RankedResult] — final ranked chunks
            rank_changes:     list showing old rank → new rank for each chunk
            score_range:      (min_score, max_score) across all candidates
        """
        if not candidates:
            return {"results": [], "rank_changes": [], "score_range": (0, 0)}

        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Original order (from RRF, 1-indexed)
        original_ranks = {c.chunk.chunk_id: i + 1 for i, c in enumerate(candidates)}

        scored = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)

        results = []
        rank_changes = []
        for new_rank, (candidate, score) in enumerate(scored[:top_n], start=1):
            old_rank = original_ranks[candidate.chunk.chunk_id]
            results.append(RankedResult(
                retrieved=candidate,
                rerank_score=round(float(score), 4),
                final_rank=new_rank,
            ))
            rank_changes.append({
                "chunk_id": candidate.chunk.chunk_id,
                "rrf_rank": old_rank,
                "rerank_rank": new_rank,
                "change": old_rank - new_rank,   # positive = moved up
                "rerank_score": round(float(score), 4),
            })

        score_values = [float(s) for s in scores]
        return {
            "results": results,
            "rank_changes": rank_changes,
            "score_range": (round(min(score_values), 4), round(max(score_values), 4)),
        }
