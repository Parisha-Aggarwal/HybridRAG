"""
src/retrieval/dense.py
----------------------
Dense retrieval using FAISS (Facebook AI Similarity Search).

How it works:
  At ingestion time:
    - Each chunk is embedded into a vector (list of 384 floats for MiniLM)
    - All vectors are stored in a FAISS index
    - The index is saved to disk

  At query time:
    - The query is embedded into a vector
    - FAISS finds the N most similar vectors in milliseconds
    - We look up which chunks those vectors belonged to

Why FAISS?
  It's the industry standard for vector search.
  On a basic laptop with 10,000 chunks it returns results in < 5ms.
  It's what powers retrieval at Spotify, Meta, and many others at scale.
"""

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List

import faiss
import numpy as np

from src.ingestion.models import Chunk
from config import settings


@dataclass
class DenseResult:
    chunk: Chunk
    score: float   # cosine similarity, 0.0–1.0 (higher = more similar)
    rank: int


class FAISSRetriever:
    """
    Stores chunk embeddings in FAISS and retrieves by cosine similarity.

    The index and chunk list are saved to disk so you only embed once,
    and can restart the server without re-ingesting.
    """

    def __init__(self, index_dir: str = None):
        self.index_dir = Path(index_dir or settings.INDEX_DIR)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.index_dir / "faiss.index"
        self.chunks_path = self.index_dir / "faiss_chunks.pkl"

        self.index: faiss.Index | None = None
        self.chunks: List[Chunk] = []   # parallel list — chunks[i] matches index vector i

        # Try loading existing index from disk on startup
        if self.index_path.exists() and self.chunks_path.exists():
            self._load()

    # ── Ingestion ──────────────────────────────────────────────

    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        """
        Add chunks and their embeddings to the FAISS index.

        Args:
            chunks: List of Chunk objects
            embeddings: 2D float32 array of shape (len(chunks), embedding_dim)
        """
        embeddings = embeddings.astype("float32")

        if self.index is None:
            dim = embeddings.shape[1]
            # IndexFlatIP = exact inner product search
            # Since embeddings are normalized, inner product == cosine similarity
            # "Flat" means brute-force (exact) search — fast enough up to ~50K chunks
            self.index = faiss.IndexFlatIP(dim)

        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self._save()
        print(f"[FAISS] Index now has {self.index.ntotal} vectors")

    def clear(self):
        """Wipe the index (useful when re-ingesting a new document set)."""
        self.index = None
        self.chunks = []
        if self.index_path.exists():
            self.index_path.unlink()
        if self.chunks_path.exists():
            self.chunks_path.unlink()
        print("[FAISS] Index cleared")

    # ── Retrieval ──────────────────────────────────────────────

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 10) -> List[DenseResult]:
        """
        Find the top_k most similar chunks to the query embedding.

        Args:
            query_embedding: 1D array of shape (dim,) — already normalized
            top_k: Number of results to return

        Returns:
            List of DenseResult, sorted by score descending
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # FAISS expects 2D input: shape (1, dim)
        query_vec = query_embedding.astype("float32").reshape(1, -1)

        # Search returns (scores, indices) arrays of shape (1, top_k)
        scores, indices = self.index.search(query_vec, min(top_k, self.index.ntotal))

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:   # FAISS returns -1 for empty slots
                continue
            results.append(DenseResult(
                chunk=self.chunks[idx],
                score=float(score),
                rank=rank + 1,
            ))

        return results

    # ── Persistence ────────────────────────────────────────────

    def _save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def _load(self):
        print(f"[FAISS] Loading existing index from {self.index_dir}")
        self.index = faiss.read_index(str(self.index_path))
        with open(self.chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        print(f"[FAISS] Loaded {self.index.ntotal} vectors")