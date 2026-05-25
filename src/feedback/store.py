"""
src/feedback/store.py
---------------------
Logs user feedback (thumbs up/down) and stores bad responses.

Why log feedback?
  Every thumbs-down is a signal that retrieval or generation failed.
  Over time, logged failures let you:
    1. Identify which queries the system struggles with
    2. Find chunks that consistently retrieve for wrong queries
       (→ improve chunking or add metadata filters)
    3. Build a fine-tuning dataset: (query, bad_answer, good_answer)
    4. Re-weight BM25 scores based on click-through signals

For now we just store it in SQLite — simple, no setup needed.
In production this would be a proper database with dashboards.
"""

from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker

from config import settings

Base = declarative_base()


# ── Database Models ────────────────────────────────────────────

class QueryLog(Base):
    """
    Every query goes here — successful or not.
    This is your full audit trail.
    """
    __tablename__ = "query_logs"

    id           = Column(Integer, primary_key=True)
    query        = Column(Text, nullable=False)
    answer       = Column(Text)
    retrieved_chunks = Column(Text)   # JSON-serialized chunk IDs
    latency_ms   = Column(Float)
    timestamp    = Column(DateTime, default=datetime.utcnow)
    chunking_strategy = Column(String(50))
    retrieval_mode    = Column(String(50))  # dense / sparse / hybrid


class FeedbackLog(Base):
    """
    Stores thumbs up / thumbs down per query.
    Links back to QueryLog via query_log_id.
    """
    __tablename__ = "feedback_logs"

    id           = Column(Integer, primary_key=True)
    query_log_id = Column(Integer)    # FK to query_logs.id
    query        = Column(Text)
    answer       = Column(Text)
    is_positive  = Column(Boolean)   # True = thumbs up, False = thumbs down
    comment      = Column(Text)       # Optional written feedback
    timestamp    = Column(DateTime, default=datetime.utcnow)


# ── FeedbackStore class ────────────────────────────────────────

class FeedbackStore:
    """
    Thin layer over SQLAlchemy for logging queries and feedback.

    Usage:
        store = FeedbackStore()
        log_id = store.log_query(query, answer, chunks, latency_ms)
        store.log_feedback(log_id, query, answer, is_positive=False)
    """

    def __init__(self):
        self.engine = create_engine(settings.DB_URL)
        Base.metadata.create_all(self.engine)  # creates tables if they don't exist
        self.Session = sessionmaker(bind=self.engine)

    def log_query(
        self,
        query: str,
        answer: str,
        chunk_ids: list,
        latency_ms: float,
        chunking_strategy: str = "overlap",
        retrieval_mode: str = "hybrid",
    ) -> int:
        """Log a query + answer. Returns the row ID for linking feedback."""
        import json
        with self.Session() as session:
            row = QueryLog(
                query=query,
                answer=answer,
                retrieved_chunks=json.dumps(chunk_ids),
                latency_ms=latency_ms,
                chunking_strategy=chunking_strategy,
                retrieval_mode=retrieval_mode,
            )
            session.add(row)
            session.commit()
            return row.id

    def log_feedback(
        self,
        query_log_id: int,
        query: str,
        answer: str,
        is_positive: bool,
        comment: str = "",
    ):
        """Log a thumbs up or down for a specific query."""
        with self.Session() as session:
            row = FeedbackLog(
                query_log_id=query_log_id,
                query=query,
                answer=answer,
                is_positive=is_positive,
                comment=comment,
            )
            session.add(row)
            session.commit()
        sentiment = "👍 positive" if is_positive else "👎 negative"
        print(f"[Feedback] Logged {sentiment} for query: '{query[:50]}...'")

    def get_bad_responses(self, limit: int = 20) -> list:
        """
        Returns the most recent thumbs-down responses.
        Use this to review where the system is failing.
        """
        with self.Session() as session:
            rows = (
                session.query(FeedbackLog)
                .filter(FeedbackLog.is_positive == False)
                .order_by(FeedbackLog.timestamp.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "query": r.query,
                    "answer": r.answer,
                    "comment": r.comment,
                    "timestamp": str(r.timestamp),
                }
                for r in rows
            ]

    def get_stats(self) -> dict:
        """Quick summary of how the system is performing."""
        with self.Session() as session:
            total_queries = session.query(QueryLog).count()
            total_feedback = session.query(FeedbackLog).count()
            positive = session.query(FeedbackLog).filter(FeedbackLog.is_positive == True).count()
            negative = session.query(FeedbackLog).filter(FeedbackLog.is_positive == False).count()
        return {
            "total_queries": total_queries,
            "total_feedback": total_feedback,
            "positive": positive,
            "negative": negative,
            "satisfaction_rate": round(positive / total_feedback, 2) if total_feedback else None,
        }