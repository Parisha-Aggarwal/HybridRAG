"""
src/retrieval/dense.py
----------------------
Dense (meaning-based) retrieval using Chroma, a vector database.

How it works:
  At ingestion time:
    - Each chunk is embedded into a vector (list of 384 floats for MiniLM)
    - Chroma stores the vector together with the chunk text and its metadata
      (category, region, section, pages, ...)
    - Everything is saved to disk automatically (data/indexes/chroma/)

  At query time:
    - The query is embedded into a vector
    - Chroma finds the N most similar vectors (cosine similarity)
    - The chunk text and metadata come back with each match

Why Chroma instead of FAISS?
  FAISS only stores vectors, so the chunks had to be kept in a separate pickle.
  Chroma keeps vectors, text and metadata together, and can filter on the
  metadata during search (e.g. only "disease" chunks) — needed for
  metadata filtering.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List

import chromadb
import numpy as np

from src.ingestion.models import Chunk
from config import settings


@dataclass
class DenseResult:
    chunk: Chunk
    score: float   # cosine similarity (higher = more similar)
    rank: int


class ChromaRetriever:
    """
    Stores chunk embeddings in Chroma and retrieves by cosine similarity.

    The collection is saved to disk, so you only embed once and can
    restart the server without re-ingesting.
    """

    COLLECTION = "chunks"

    def __init__(self, index_dir: str = None):
        self.index_dir = Path(index_dir or settings.INDEX_DIR)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.index_dir / "chroma"),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self.collection = self._get_collection()
        if self.collection.count():
            print(f"[Chroma] Loaded {self.collection.count()} vectors")

    def _get_collection(self):
        # We pass our own embeddings, so Chroma's built-in embedding model is not used.
        # "cosine" makes distance = 1 - cosine similarity.
        return self.client.get_or_create_collection(
            self.COLLECTION,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Ingestion ──────────────────────────────────────────────

    def add(self, chunks: List[Chunk], embeddings: np.ndarray):
        """
        Add chunks and their embeddings to Chroma.
        Old chunks of the same documents are removed first, so re-ingesting
        a file replaces it instead of duplicating it.

        Args:
            chunks: List of Chunk objects
            embeddings: 2D float array of shape (len(chunks), embedding_dim)
        """
        doc_ids = list({c.doc_id for c in chunks})
        if self.collection.count():
            self.collection.delete(where={"doc_id": {"$in": doc_ids}})
        batch = self.client.get_max_batch_size()
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self.collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=embeddings[i:i + batch].astype("float32").tolist(),
                documents=[c.text for c in part],
                metadatas=[_to_chroma_metadata(c) for c in part],
            )
        print(f"[Chroma] Index now has {self.collection.count()} vectors")

    def remove(self, doc_id: str):
        """Remove all chunks of one document (e.g. a file now skipped in sources.csv)."""
        if self.collection.count():
            self.collection.delete(where={"doc_id": doc_id})

    def clear(self):
        """Wipe the index (useful when re-ingesting a new document set)."""
        self.client.delete_collection(self.COLLECTION)
        self.collection = self._get_collection()
        print("[Chroma] Index cleared")

    # ── Retrieval ──────────────────────────────────────────────

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 10, topics: List[str] = None) -> List[DenseResult]:
        """
        Find the top_k most similar chunks to the query embedding.

        Args:
            query_embedding: 1D array of shape (dim,) — already normalized
            top_k: Number of results to return
            topics: If given, only search chunks tagged with at least one of these topics

        Returns:
            List of DenseResult, sorted by score descending
        """
        count = self.collection.count()
        if count == 0:
            return []

        where = None
        if topics:
            conditions = [{"topics": {"$contains": t}} for t in topics]
            where = conditions[0] if len(conditions) == 1 else {"$or": conditions}

        found = self.collection.query(
            query_embeddings=[query_embedding.astype("float32").tolist()],
            n_results=min(top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        results = []
        for rank, (chunk_id, text, meta, distance) in enumerate(zip(
            found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0]
        )):
            results.append(DenseResult(
                chunk=_from_chroma(chunk_id, text, meta),
                score=1.0 - float(distance),
                rank=rank + 1,
            ))
        return results


def _to_chroma_metadata(chunk: Chunk) -> dict:
    """
    Chroma metadata values must be str, int, float or bool (no None),
    or a non-empty list of strings (used for "topics").
    doc_id and chunk_index are stored too, so the Chunk can be rebuilt.
    """
    meta = {k: v for k, v in chunk.metadata.items()
            if isinstance(v, (str, int, float, bool))
            or (isinstance(v, list) and v and all(isinstance(x, str) for x in v))}
    meta["doc_id"] = chunk.doc_id
    meta["chunk_index"] = chunk.chunk_index
    return meta


def _from_chroma(chunk_id: str, text: str, meta: dict) -> Chunk:
    meta = dict(meta)
    return Chunk(
        text=text,
        doc_id=meta.pop("doc_id"),
        chunk_id=chunk_id,
        chunk_index=meta.pop("chunk_index"),
        metadata=meta,
    )
