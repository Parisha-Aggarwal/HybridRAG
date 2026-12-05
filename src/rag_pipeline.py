"""
src/rag_pipeline.py
-------------------
The main RAG pipeline: takes a query → returns an answer + sources.
 
Full flow (Phase 2 — with reranker):
  user query (string)
      ↓
  EmbeddingModel.embed_one()          (query → 384-dim vector)
      ↓
  HybridRetriever.retrieve()          (Chroma + BM25 + RRF → top-K HybridResults)
      ↓
  CrossEncoderReranker.rerank()       (cross-encoder re-scores top-K → top-N)
      ↓
  GeminiLLM.generate()                (question + top-N chunks → answer)
      ↓
  FeedbackStore.log_query()           (saves everything to SQLite)
      ↓
  RAGResponse (answer + sources + ALL scores + latency)
"""
 
import time
from dataclasses import dataclass, field
from typing import List, Optional
 
from src.ingestion.embedder import EmbeddingModel
from src.retrieval.dense import ChromaRetriever
from src.retrieval.sparse import BM25Retriever
from src.retrieval.hybrid import HybridRetriever, HybridResult
from src.reranking.cross_encoder import CrossEncoderReranker, RankedResult
from src.generation.gemini_llm import GeminiLLM
from src.feedback.store import FeedbackStore
from config import settings
 
 
@dataclass
class SourceChunk:
    """
    One chunk shown to the user alongside the answer.
    Carries every score so the UI can show full transparency.
    """
    chunk_id: str
    doc_id: str
    text: str
    rrf_score: float
    dense_score: Optional[float]
    sparse_score: Optional[float]
    dense_rank: Optional[int]
    sparse_rank: Optional[int]
    rerank_score: Optional[float] = None
    metadata: dict = field(default_factory=dict)   # section, pages, publisher, topics, ...

@dataclass
class RAGResponse:
    """Full response returned to the caller (API, CLI, or UI)."""
    query: str
    answer: str
    sources: List[SourceChunk]
    latency_ms: float
    reranker_used: bool = False
    query_log_id: int = 0
    language: str = "en"
    search_query: str = ""   # English text used for retrieval (translated if Hindi)

class RAGPipeline:
    """
    End-to-end RAG pipeline with optional reranking.
    Initialize once at server startup, call .query() per request.
    """

    def __init__(self, use_reranker:bool = True):
        """
        Args:
            use_reranker: If True, loads the cross-encoder and uses it.
                          Set False to compare with/without reranking.
        """
        print("[RAG] Initializing pipeline components...")

        self.embedder = EmbeddingModel()
        self.dense = ChromaRetriever()
        self.sparse = BM25Retriever()
        self.retriever = HybridRetriever(self.dense, self.sparse)
        self.llm = GeminiLLM()
        self.feedback = FeedbackStore()

        # Reranker model is lazy-loaded on first rerank() call
        self.reranker = CrossEncoderReranker() if use_reranker else None
        self.use_reranker = use_reranker

        status = "with reranker ✓" if use_reranker else "WITHOUT reranker"
        print(f"[RAG] Pipeline ready ({status})!\n")

    def query(
        self,
        question: str,
        top_k: int = None,
        top_n: int = None,
        use_reranker: bool = None,
        language: str = "en",
    ) -> RAGResponse:
        """
        Run the full RAG pipeline for a user question.
 
        Args:
            question:     The user's natural language question
            top_k:        Chunks to retrieve from Chroma+BM25 (default from config)
            top_n:        Chunks to pass to Gemini after reranking (default from config)
            use_reranker: Override the pipeline-level reranker setting per-request
            language:     "en" or "hi". Hindi questions are translated to English
                          for retrieval, and the answer is written in Hindi.
 
        Returns:
            RAGResponse with answer, all scores, and latency
        """
        top_k = top_k or settings.TOP_K
        top_n = top_n or settings.TOP_N
        should_rerank = use_reranker if use_reranker is not None else self.use_reranker
 
        if language not in ("en", "hi"):
            raise ValueError(f"Unsupported language: {language}")

        start = time.perf_counter()

        # The documents are in English, so search with an English question
        search_query = self.llm.translate_to_english(question) if language == "hi" else question

        query_embedding = self.embedder.embed_one(search_query)
        retrieved: List[HybridResult] = self.retriever.retrieve(
            query=search_query,
            query_embedding=query_embedding,
            top_k=top_k,
        )

        if not retrieved:
            return RAGResponse(
                query=question,
                answer="No documents ingested yet. Run: python run.py ingest",
                sources=[],
                latency_ms=0,
                reranker_used=False,
                language=language,
                search_query=search_query,
            )
        
        # Cross-encoder reads (query + chunk) jointly → more accurate ranking
        # Input:  top_k HybridResults (e.g. 10)
        # Output: top_n RankedResults  (e.g. 4), better ordered
        reranker_used = False
 
        if should_rerank and self.reranker is not None:
            ranked: List[RankedResult] = self.reranker.rerank(
                query=search_query,
                candidates=retrieved,
                top_n=top_n,
            )
            reranker_used = True
            sources = [
                SourceChunk(
                    chunk_id=r.chunk.chunk_id,
                    doc_id=r.chunk.doc_id,
                    text=r.chunk.text,
                    rrf_score=round(r.rrf_score, 5),
                    dense_score=round(r.dense_score, 4) if r.dense_score else None,
                    sparse_score=round(r.sparse_score, 4) if r.sparse_score else None,
                    dense_rank=r.dense_rank,
                    sparse_rank=r.sparse_rank,
                    rerank_score=r.rerank_score,
                    metadata=r.chunk.metadata,
                )
                for r in ranked
            ]
            llm_chunks = ranked
 
        else:
            # Reranker skipped — just slice top_n from retrieval results
            top_chunks = retrieved[:top_n]
            sources = [
                SourceChunk(
                    chunk_id=r.chunk.chunk_id,
                    doc_id=r.chunk.doc_id,
                    text=r.chunk.text,
                    rrf_score=round(r.rrf_score, 5),
                    dense_score=round(r.dense_score, 4) if r.dense_score else None,
                    sparse_score=round(r.sparse_score, 4) if r.sparse_score else None,
                    dense_rank=r.dense_rank,
                    sparse_rank=r.sparse_rank,
                    rerank_score=None,
                    metadata=r.chunk.metadata,
                )
                for r in top_chunks
            ]
            llm_chunks = top_chunks

        answer = self.llm.generate(question, llm_chunks, language=language)
        latency_ms = (time.perf_counter() - start) * 1000

        # ──Log everything to SQLite ──
        log_id = self.feedback.log_query(
            query=question,
            answer=answer,
            chunk_ids=[s.chunk_id for s in sources],
            latency_ms=latency_ms,
            retrieval_mode="hybrid+rerank" if reranker_used else "hybrid",
        )
 
        return RAGResponse(
            query=question,
            answer=answer,
            sources=sources,
            latency_ms=round(latency_ms, 1),
            reranker_used=reranker_used,
            query_log_id=log_id,
            language=language,
            search_query=search_query,
        )
