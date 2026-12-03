"""
src/retrieval/sparse.py
-----------------------
Sparse keyword retrieval using BM25 (Best Match 25).
 
How BM25 works (plain English):
  BM25 is an improved version of TF-IDF (term frequency × inverse document frequency).
  It answers: "which chunks contain the query words, and how importantly?"
 
  Key ideas:
    - Chunks that contain rare query words score higher (IDF part)
    - Chunks where the word appears many times score higher (TF part)
    - BUT with diminishing returns — 10 occurrences isn't 10× better than 1
    - Shorter chunks are not penalized for lower raw frequency (length normalization)
 
  Example query: "neural network training"
    - A chunk mentioning "training" 5 times scores higher than one mentioning it once
    - But "neural" in a chunk about AI scores very high because it's a rare word overall
    - A short chunk and long chunk with same number of matches score similarly
 
Why BM25 + dense retrieval together?
  Dense (Chroma) is great for: semantic matches, paraphrases, concept matching
    Query "how does a car engine work?" → finds chunks about "combustion" and "pistons"
    even if neither word appears in the query.
 
  BM25 is great for: exact keyword matches, named entities, technical terms
    Query "BERT fine-tuning" → finds chunks that literally contain "BERT fine-tuning"
    Dense might return related ML content but miss the specific term.
 
  Together they cover each other's blind spots — that's the power of hybrid retrieval.
"""
 
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List
 
from rank_bm25 import BM25Okapi
 
from src.ingestion.models import Chunk
from config import settings

def _tokenize(text: str) -> List[str]:
    """Lowercase words without punctuation, so "planthopper?" matches "planthopper"."""
    return re.findall(r"\w+", text.lower())

@dataclass
class SparseResult:
    chunk: Chunk
    score: float   # BM25 score (unbounded, higher = more relevant)
    rank: int

class BM25Retriever:
    """
    Builds a BM25 index over chunk texts and retrieves by keyword match.
    """
 
    def __init__(self, index_dir: str = None):
        self.index_dir = Path(index_dir or settings.INDEX_DIR)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "bm25.pkl"
 
        self.bm25: BM25Okapi | None = None
        self.chunks: List[Chunk] = []
 
        if self.index_path.exists():
            self._load()
    
    # ── Ingestion ──────────────────────────────────────────────

    def add(self, chunks: List[Chunk]):
        """
        Build or rebuild the BM25 index from a list of chunks.
 
        Old chunks of the same documents are removed first, so re-ingesting
        a file replaces it instead of duplicating it.

        Note: BM25Okapi doesn't support incremental updates — we rebuild each time.
        For large corpora this would need a smarter strategy, but for a laptop
        project this is perfectly fine.
        """
        doc_ids = {c.doc_id for c in chunks}
        self.chunks = [c for c in self.chunks if c.doc_id not in doc_ids]
        self.chunks.extend(chunks)

        tokenized = [_tokenize(chunk.text) for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

        self._save()
        print(f"[BM25] Index built with {len(self.chunks)} chunks")

    def remove(self, doc_id: str):
        """Remove all chunks of one document (e.g. a file now skipped in sources.csv)."""
        kept = [c for c in self.chunks if c.doc_id != doc_id]
        if len(kept) == len(self.chunks):
            return
        self.chunks = kept
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in kept]) if kept else None
        self._save()
        print(f"[BM25] Removed '{doc_id}', index now has {len(kept)} chunks")

    def clear(self):
        self.bm25 = None
        self.chunks = []
        if self.index_path.exists():
            self.index_path.unlink()
        print("[BM25] Index cleared")

    # ── Retrieval ──────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 10, topics: List[str] = None)-> List[SparseResult]:
        """
        Find top_k chunks by BM25 score for the given query string.
        If topics are given, only chunks tagged with at least one of them are considered.
        """
        if self.bm25 is None or not self.chunks:
            return []
        
        query_tokens = _tokenize(query)

        scores = self.bm25.get_scores(query_tokens)

        candidates = range(len(scores))
        if topics:
            wanted = set(topics)
            candidates = [i for i in candidates
                          if wanted & set(self.chunks[i].metadata.get("topics", []))]

        top_indices = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] == 0.0:
                # Skip chunks with zero score — they have no matching keywords
                continue
            results.append(SparseResult(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                rank=rank + 1,
            ))
 
        return results
    
    # ── Persistence ────────────────────────────────────────────
 
    def _save(self):
        with open(self.index_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
 
    def _load(self):
        print(f"[BM25] Loading existing index from {self.index_dir}")
        with open(self.index_path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]
        print(f"[BM25] Loaded {len(self.chunks)} chunks")
 
