"""------------------------
Three chunking strategies. Each one splits a document into Chunk objects.
 
Why chunking matters:
  LLMs have a context window limit. You can't feed a 50-page PDF into Gemini directly.
  Chunking breaks documents into smaller pieces that fit in the context window,
  and makes retrieval more precise — instead of returning an entire document,
  you return just the relevant piece.
 
The three strategies:
  1. FixedChunker      — simplest, fast, ignores meaning
  2. OverlapChunker    — like fixed but repeats some words at boundaries
  3. SemanticChunker   — splits at topic boundaries using sentence embeddings
"""

import re
from abc import ABC, abstractmethod
from typing import List
 
from src.ingestion.models import Chunk

class BaseChunker(ABC):
 
    @abstractmethod
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        ...
 
    def _clean(self, text: str) -> str:
        """Basic cleaning shared by all strategies."""
        # Collapse multiple whitespace/newlines into single space
        text = re.sub(r"\s+", " ", text)
        return text.strip()

class FixedChunker(BaseChunker):
     def __init__(self, chunk_size: int = 300):
        self.chunk_size = chunk_size

     def chunk(self, text, doc_id) -> List[Chunk]:
          text = self._clean(text)
          words = text.split()
          chunks=[]

          for i, start in enumerate(range(0, len(words), self.chunk_size)):
              word_slice = words[start: start + self.chunk_size]

              if not word_slice:
                  break
              
              chunk_text = " ".join(word_slice)
              chunks.append(Chunk(
                  text=chunk_text,
                  doc_id=doc_id,
                  chunk_id=f"{doc_id}_fixed_{i}",
                  chunk_index=i,
                  metadata={"strategy": "fixed", "chunk_size": self.chunk_size},
              ))
 
          return chunks
     
class OverlapChunker(BaseChunker):
     def __init__(self, chunk_size: int = 300, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

     def chunk(self, text, doc_id) -> List[Chunk]:
          text = self._clean(text)
          words = text.split()
          chunks=[]

          step = self.chunk_size - self.overlap  # how far to advance each time
          i = 0
          idx = 0
 
          while i < len(words):
              word_slice = words[i : i + self.chunk_size]
              chunk_text = " ".join(word_slice)
  
              chunks.append(Chunk(
                  text=chunk_text,
                  doc_id=doc_id,
                  chunk_id=f"{doc_id}_overlap_{idx}",
                  chunk_index=idx,
                  metadata={
                      "strategy": "overlap",
                      "chunk_size": self.chunk_size,
                      "overlap": self.overlap,
                      "word_start": i,
                  },
              ))
  
              if i + self.chunk_size >= len(words):
                  break  # this chunk already reached the end of the text
              i += step
              idx += 1
  
          return chunks
     
class SemanticChunker(BaseChunker):
    def __init__(self, threshold: float = 0.4, max_chunk_words: int = 400):
        self.threshold = threshold
        self.max_chunk_words = max_chunk_words
        self._model = None  # loaded lazily to avoid slow startup
 
    @property
    def model(self):
        """Load the embedding model only when first needed (lazy loading)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            # Using a tiny model here since we only need relative similarity
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._model
 
    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitter using punctuation."""
        # Split on . ! ? followed by space and capital letter
        sentences = re.split(r"(?<=[.!?])\s+", text)
        # Remove empty strings
        return [s.strip() for s in sentences if s.strip()]
 
    def chunk(self, text: str, doc_id: str) -> List[Chunk]:
        import numpy as np
 
        text = self._clean(text)
        sentences = self._split_sentences(text)
 
        # Edge case: if there's only one sentence, return it as one chunk
        if len(sentences) <= 1:
            return [Chunk(
                text=text,
                doc_id=doc_id,
                chunk_id=f"{doc_id}_semantic_0",
                chunk_index=0,
                metadata={"strategy": "semantic", "threshold": self.threshold},
            )]
 
        # Embed all sentences in one batch (efficient)
        embeddings = self.model.encode(sentences, normalize_embeddings=True)
        # normalize_embeddings=True → cosine similarity = dot product (fast)
 
        # Compute similarity between each consecutive pair
        similarities = [
            float(np.dot(embeddings[i], embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ]
 
        # Build chunks by grouping sentences until similarity drops
        chunks = []
        current_sentences = [sentences[0]]
        chunk_index = 0
 
        for i, sim in enumerate(similarities):
            next_sentence = sentences[i + 1]
            current_words = sum(len(s.split()) for s in current_sentences)
 
            # Start new chunk if: topic changed OR chunk is getting too long
            topic_changed = sim < self.threshold
            too_long = (current_words + len(next_sentence.split())) > self.max_chunk_words
 
            if topic_changed or too_long:
                chunk_text = " ".join(current_sentences)
                chunks.append(Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}_semantic_{chunk_index}",
                    chunk_index=chunk_index,
                    metadata={
                        "strategy": "semantic",
                        "threshold": self.threshold,
                        "split_similarity": sim,
                        "num_sentences": len(current_sentences),
                    },
                ))
                current_sentences = [next_sentence]
                chunk_index += 1
            else:
                current_sentences.append(next_sentence)
 
        # Don't forget the last group
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(Chunk(
                text=chunk_text,
                doc_id=doc_id,
                chunk_id=f"{doc_id}_semantic_{chunk_index}",
                chunk_index=chunk_index,
                metadata={
                    "strategy": "semantic",
                    "threshold": self.threshold,
                    "num_sentences": len(current_sentences),
                },
            ))
 
        return chunks
    
def chunk_table(text: str, doc_id: str, max_words: int = 300) -> List[Chunk]:
    """
    Split a table into chunks of whole rows (one row per line).
    A row is never cut in the middle, so every value stays with its column name.
    """
    chunks = []
    current = []
    current_words = 0

    def add_chunk():
        chunks.append(Chunk(
            text="\n".join(current),
            doc_id=doc_id,
            chunk_id=f"{doc_id}_table_{len(chunks)}",
            chunk_index=len(chunks),
            metadata={"strategy": "table", "num_rows": len(current)},
        ))

    rows = []
    for row in text.splitlines():
        words = row.split()
        # A single row longer than max_words is cut into pieces (rare)
        for i in range(0, max(len(words), 1), max_words):
            rows.append(" ".join(words[i:i + max_words]))

    for row in rows:
        words = len(row.split())
        if current and current_words + words > max_words:
            add_chunk()
            current, current_words = [], 0
        current.append(row)
        current_words += words
    if current:
        add_chunk()
    return chunks


def get_chunker(strategy: str, chunk_size: int = 300, overlap: int = 50) -> BaseChunker:
    """
    Convenience factory so you can do:
        chunker = get_chunker("overlap")
    instead of importing each class separately.
    """
    strategies = {
        "fixed": lambda: FixedChunker(chunk_size=chunk_size),
        "overlap": lambda: OverlapChunker(chunk_size=chunk_size, overlap=overlap),
        "semantic": lambda: SemanticChunker(),
    }
    if strategy not in strategies:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(strategies)}")
    return strategies[strategy]()
