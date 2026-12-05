"""
-------------------------
Wraps the sentence-transformers embedding model.
 
Why wrap it instead of using it directly?
  - Single place to change the model later (swap all-MiniLM → bge-large in one line)
  - Handles batching automatically so you don't hit memory issues on large datasets
  - Consistent normalize_embeddings=True everywhere (needed for cosine similarity)
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
 
from config import settings

class EmbeddingModel:
    """
    Thin wrapper around SentenceTransformer.
 
    Usage:
        embedder = EmbeddingModel()
        vec = embedder.embed_one("What causes rice blast?")
        vecs = embedder.embed_many(["sentence one", "sentence two"])
    """

    def __init__(self,model_name:str=None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        print(f"[Embedder] Loading '{model_name}'... (first time downloads ~80 MB)")

        self.model = SentenceTransformer(self.model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Ready. Embedding dimension: {self.dimension}")

    def embed_one(self, text: str) -> np.ndarray:
        """
        Embed a single string → returns a 1D numpy array of shape (dimension,).
        Used for query embedding at retrieval time.
        """

        return self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False
            )
    
    def embed_many(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a single string → returns a 1D numpy array of shape (dimension,).
        Used for query embedding at retrieval time.
        """

        return self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True
            )
