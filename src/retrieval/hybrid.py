"""
Combines dense (Chroma) and sparse (BM25) results using
Reciprocal Rank Fusion (RRF).
 
Why RRF instead of score normalization?
  Dense scores are cosine similarities (0.0 to 1.0).
  BM25 scores are unbounded (could be 0.5 or 47.3 depending on corpus).
  These two scales are completely incompatible — you can't just add them.
 
  Option A: Normalize both to 0-1 range, then add.
    Problem: min-max normalization is sensitive to outliers.
    One very high BM25 score compresses everything else near zero.
 
  Option B: RRF — only use the RANK, ignore the raw score.
    RRF formula: score(doc) = Σ  1 / (k + rank_in_list)
    k=60 is the standard constant from the original paper.
    A document ranked #1 by dense contributes 1/(60+1) = 0.0164
    A document ranked #1 by sparse contributes another 1/(60+1) = 0.0164
    A document ranked #3 by both contributes 2 × 1/(60+3) = 0.0317
    Total RRF score = sum of contributions from each retrieval method
 
  This is robust, parameter-free (k=60 works everywhere), and
  consistently outperforms score-based fusion in benchmarks.
"""
from dataclasses import dataclass
from typing import List, Optional
 
from src.ingestion.models import Chunk
from src.retrieval.dense import ChromaRetriever, DenseResult
from src.retrieval.sparse import BM25Retriever, SparseResult
from src.retrieval.topics import find_topics
 
@dataclass
class HybridResult:
    """
    One result from hybrid retrieval.
    Carries both individual scores for transparency (shown in UI).
    """
    chunk: Chunk
    rrf_score: float            # Final fusion score (used for ranking)
    dense_score: Optional[float]  # Raw cosine similarity (None if not in dense results)
    sparse_score: Optional[float] # Raw BM25 score (None if not in sparse results)
    dense_rank: Optional[int]     # Position in Chroma results (1-indexed)
    sparse_rank: Optional[int]    # Position in BM25 results (1-indexed)
    rank: int 

class HybridRetriever:
    def __init__(
        self, 
        dense_retriever: ChromaRetriever,
        sparse_retriever:BM25Retriever,
        rrf_k:int= 60
    ):
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.rrf_k = rrf_k
    
    def retrieve(
        self,
        query: str,
        query_embedding,          # numpy array, already computed by pipeline
        top_k: int = 10,
        ) -> List[HybridResult]:
        """
        If the question names a pest/disease (see topics.py), search only the
        chunks tagged with it first. If that gives fewer than top_k results,
        fill the remaining places from a normal search over all chunks.
        If no topic is named, search all chunks.
        """
        topics = find_topics(query)
        if not topics:
            return self._fuse(query, query_embedding, top_k)

        results = self._fuse(query, query_embedding, top_k, topics)
        if len(results) < top_k:
            seen = {r.chunk.chunk_id for r in results}
            for r in self._fuse(query, query_embedding, top_k):
                if len(results) == top_k:
                    break
                if r.chunk.chunk_id not in seen:
                    results.append(r)
            for rank, r in enumerate(results, start=1):
                r.rank = rank
        return results

    def _fuse(
        self,
        query: str,
        query_embedding,
        top_k: int,
        topics: List[str] = None,
        ) -> List[HybridResult]:
        """Run Chroma + BM25 (optionally limited to topics) and fuse with RRF."""
        fetch_k = top_k*2
        dense_results: List[DenseResult] = self.dense.retrieve(query_embedding, top_k=fetch_k, topics=topics)
        sparse_results: List[SparseResult] = self.sparse.retrieve(query, top_k=fetch_k, topics=topics)

        dense_rank_map  = {r.chunk.chunk_id: r.rank  for r in dense_results}
        sparse_rank_map = {r.chunk.chunk_id: r.rank  for r in sparse_results}

        dense_score_map  = {r.chunk.chunk_id: r.score  for r in dense_results}
        sparse_score_map = {r.chunk.chunk_id: r.score for r in sparse_results}

        chunk_map = {}
        for r in dense_results:
            chunk_map[r.chunk.chunk_id] = r.chunk
        for r in sparse_results:
            chunk_map[r.chunk.chunk_id] = r.chunk
 
        all_chunk_ids = set(dense_rank_map.keys()) | set(sparse_rank_map.keys())

        rrf_scores = {}
        for cid in all_chunk_ids:
            score = 0.0
            if cid in dense_rank_map:
                score += 1.0 / (self.rrf_k + dense_rank_map[cid])
            if cid in sparse_rank_map:
                score += 1.0 / (self.rrf_k + sparse_rank_map[cid])
            rrf_scores[cid] = score

        sorted_ids = sorted(all_chunk_ids, key=lambda cid: rrf_scores[cid], reverse=True)
        top_ids = sorted_ids[:top_k]
 
        # Step 6: Build final result objects
        results = []
        for rank, cid in enumerate(top_ids, start=1):
            results.append(HybridResult(
                chunk=chunk_map[cid],
                rrf_score=rrf_scores[cid],
                dense_score=dense_score_map.get(cid),
                sparse_score=sparse_score_map.get(cid),
                dense_rank=dense_rank_map.get(cid),
                sparse_rank=sparse_rank_map.get(cid),
                rank=rank,
            ))
 
        return results

