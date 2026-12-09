"""
src/api/main.py
---------------
FastAPI server exposing the RAG pipeline as HTTP endpoints.

Endpoints:
  GET  /             — Farmer-facing chat website (files in web/)
  POST /ingest       — Add a document to the indexes
  POST /query        — Ask a question, get an answer + sources
  POST /translate    — Translate an English answer into Hindi (website language toggle)
  POST /feedback     — Submit thumbs up/down for a response
  GET  /stats        — See feedback stats
  GET  /health       — Health check (useful for monitoring)

Why FastAPI?
  - Async-ready (important for I/O — API calls to Gemini)
  - Auto-generates Swagger UI at /docs (visit it in your browser!)
  - Pydantic models give you automatic input validation + clear error messages
  - Industry standard for ML inference APIs
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from contextlib import asynccontextmanager

from config import settings
from src.rag_pipeline import RAGPipeline, RAGResponse, SourceChunk
from src.feedback.store import FeedbackStore

# ── Lifespan: initialize heavy components once at startup ──────
# (instead of re-loading models on every request)

pipeline: Optional[RAGPipeline] = None
feedback_store: Optional[FeedbackStore] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, feedback_store
    print("[API] Starting up — loading models...")
    pipeline = RAGPipeline()
    feedback_store = FeedbackStore()
    print("[API] Ready to serve requests!")
    yield
    print("[API] Shutting down...")

app = FastAPI(
    title="Production RAG System",
    description="Hybrid retrieval (Chroma + BM25) with Gemini generation",
    version="1.0.0",
    lifespan=lifespan,
)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


# ── Request / Response models ──────────────────────────────────

class IngestRequest(BaseModel):
    text: str
    doc_id: str
    # Optional catalog details, same fields as sources.csv
    # (category, publisher, region, scope, year, language)
    metadata: dict = {}

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Rice blast is caused by the fungus Magnaporthe oryzae...",
                "doc_id": "rice_blast_notes.txt",
                "metadata": {"category": "disease", "publisher": "ICAR-NRRI", "language": "en"}
            }
        }

class IngestResponse(BaseModel):
    doc_id: str
    num_chunks: int
    message: str

class QueryRequest(BaseModel):
    question: str
    top_k: int = 10
    top_n: int = 4
    use_reranker: bool = True   # NEW: toggle reranker per request
    language: Literal["en", "hi"] = "en"   # answer language; Hindi is translated for search

    class Config:
        json_schema_extra = {
            "example": {
                "question": "How can I control stem borer in rice?",
                "top_k": 10,
                "top_n": 4,
                "use_reranker": True,
            }
        }

class QueryResponseModel(BaseModel):
    query: str
    answer: str
    sources: List[dict]
    latency_ms: float
    reranker_used: bool          # NEW: tells caller if reranker ran
    query_log_id: int
    language: str
    search_query: str            # English text used for retrieval

class TranslateRequest(BaseModel):
    text: str = Field(max_length=10000)

class FeedbackRequest(BaseModel):
    query_log_id: int
    query: str
    answer: str
    is_positive: bool
    comment: Optional[str] = ""

    class Config:
        json_schema_extra = {
            "example": {
                "query_log_id": 1,
                "query": "How can I control stem borer in rice?",
                "answer": "Stem borer can be managed by...",
                "is_positive": False,
                "comment": "Answer was too vague"
            }
        }


# ── Routes ─────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def home():
    """The farmer-facing chat website."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health():
    """Quick check that the server is running."""
    return {"status": "ok", "model": settings.GEMINI_MODEL}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    """
    Add a document to the RAG indexes.
    The document is chunked, embedded, and stored in Chroma + BM25.
    """
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if not req.doc_id.strip():
        raise HTTPException(status_code=400, detail="doc_id cannot be empty")

    from src.ingestion.pipeline import IngestionPipeline
    ingest_pipeline = IngestionPipeline(
        embedder=pipeline.embedder,
        dense_retriever=pipeline.dense,
        sparse_retriever=pipeline.sparse,
    )
    chunks = ingest_pipeline.ingest_text(req.text, req.doc_id, req.metadata)

    return IngestResponse(
        doc_id=req.doc_id,
        num_chunks=len(chunks),
        message=f"Successfully indexed {len(chunks)} chunks from '{req.doc_id}'"
    )


@app.post("/query", response_model=QueryResponseModel)
def query(req: QueryRequest):
    """
    Ask a question. Returns the answer, source chunks, and retrieval scores.
    Visit /docs to try this interactively.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    response: RAGResponse = pipeline.query(
        question=req.question,
        top_k=req.top_k,
        top_n=req.top_n,
        use_reranker=req.use_reranker,
        language=req.language,
    )

    return QueryResponseModel(
        query=response.query,
        answer=response.answer,
        sources=[
            {
                "chunk_id": s.chunk_id,
                "doc_id": s.doc_id,
                "text": s.text[:300] + "..." if len(s.text) > 300 else s.text,
                "rrf_score": s.rrf_score,
                "dense_score": s.dense_score,
                "sparse_score": s.sparse_score,
                "dense_rank": s.dense_rank,
                "sparse_rank": s.sparse_rank,
                "rerank_score": s.rerank_score,   # NEW
                "metadata": s.metadata,           # section, pages, publisher, topics
            }
            for s in response.sources
        ],
        latency_ms=response.latency_ms,
        reranker_used=response.reranker_used,     # NEW
        query_log_id=response.query_log_id,
        language=response.language,
        search_query=response.search_query,
    )


@app.post("/translate")
def translate(req: TranslateRequest):
    """Translate an English answer into Hindi. Used by the website's हिंदी toggle."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        return {"text": pipeline.llm.translate_to_hindi(req.text)}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Translation failed: {e}")


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    """
    Submit thumbs up or down for a response.
    This data is stored and can be used to improve the system.
    """
    feedback_store.log_feedback(
        query_log_id=req.query_log_id,
        query=req.query,
        answer=req.answer,
        is_positive=req.is_positive,
        comment=req.comment or "",
    )
    return {"message": "Feedback recorded. Thank you!"}


@app.get("/stats")
def stats():
    """See overall feedback statistics."""
    return feedback_store.get_stats()


@app.get("/bad-responses")
def bad_responses(limit: int = 10):
    """Returns the most recent thumbs-down responses for review."""
    return {"bad_responses": feedback_store.get_bad_responses(limit=limit)}