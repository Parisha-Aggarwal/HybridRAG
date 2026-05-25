"""
src/ingestion/pipeline.py
-------------------------
The ingestion pipeline: takes raw text files → chunks → embeds → indexes.

This is the WRITE path of the system.
You run this once (or when you add new documents).
The retrieval path (READ) then queries the saved indexes.

Flow:
  raw text file
      ↓
  Chunker  (splits into Chunk objects)
      ↓
  EmbeddingModel  (converts chunk texts → vectors)
      ↓
  FAISSRetriever.add()  (stores vectors in FAISS index)
  BM25Retriever.add()   (builds BM25 keyword index)
      ↓
  saved to disk  (data/indexes/)
"""

import time
from pathlib import Path
from typing import List

from src.ingestion.chunker import get_chunker, BaseChunker
from src.ingestion.embedder import EmbeddingModel
from src.ingestion.models import Chunk
from src.retrieval.dense import FAISSRetriever
from src.retrieval.sparse import BM25Retriever
from config import settings


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow.
    """

    def __init__(
        self,
        chunker: BaseChunker = None,
        embedder: EmbeddingModel = None,
        dense_retriever: FAISSRetriever = None,
        sparse_retriever: BM25Retriever = None,
    ):
        # Use provided components or create defaults
        # This pattern (dependency injection) makes it easy to swap
        # components in tests or experiments
        self.chunker = chunker or get_chunker(
            strategy=settings.CHUNKING_STRATEGY,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
        )
        self.embedder = embedder or EmbeddingModel()
        self.dense = dense_retriever or FAISSRetriever()
        self.sparse = sparse_retriever or BM25Retriever()

    def ingest_text(self, text: str, doc_id: str) -> List[Chunk]:
        """
        Ingest a single document given as a string.

        Args:
            text:   Full document text
            doc_id: A unique name/ID for this document (e.g. "ml_notes.txt")

        Returns:
            List of Chunk objects that were indexed
        """
        start = time.time()
        print(f"\n[Pipeline] Ingesting '{doc_id}'...")

        # Step 1: Chunk the document
        chunks = self.chunker.chunk(text, doc_id)
        print(f"[Pipeline] Created {len(chunks)} chunks using '{type(self.chunker).__name__}'")

        # Step 2: Embed all chunk texts
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_many(texts)
        print(f"[Pipeline] Embedded {len(texts)} chunks → shape {embeddings.shape}")

        # Step 3: Add to both indexes
        self.dense.add(chunks, embeddings)
        self.sparse.add(chunks)

        elapsed = time.time() - start
        print(f"[Pipeline] Done in {elapsed:.2f}s\n")
        return chunks

    def ingest_file(self, file_path: str) -> list:
        """
        Ingest any supported file: .txt .pdf .docx .csv .md
        The parser converts it to plain text first, then the
        rest of the pipeline (chunker, embedder, indexes) is unchanged.
        """
        from src.ingestion.parser import DocumentParser
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        text = DocumentParser().to_text(file_path)
        return self.ingest_text(text, doc_id=path.name)

    def ingest_folder(self, folder_path: str) -> dict:
        """
        Ingest all supported files in a folder.
        Picks up: .txt .pdf .docx .csv .md
        Returns: Dict of {filename: num_chunks}
        """
        from src.ingestion.parser import DocumentParser
        folder = Path(folder_path)
        all_files = []
        for ext in DocumentParser.SUPPORTED:
            all_files.extend(folder.glob(f"*{ext}"))
        if not all_files:
            print(f"[Pipeline] No supported files found in {folder_path}")
            print(f"[Pipeline] Supported formats: {DocumentParser.SUPPORTED}")
            return {}
        results = {}
        for file in sorted(all_files):
            try:
                chunks = self.ingest_file(str(file))
                results[file.name] = len(chunks)
            except Exception as e:
                print(f"[Pipeline] Skipping {file.name}: {e}")
        print(f"\n[Pipeline] Ingested {len(results)} files, {sum(results.values())} total chunks")
        return results

    def clear_indexes(self):
        """Wipe all indexes — useful when starting fresh or switching chunking strategy."""
        self.dense.clear()
        self.sparse.clear()
        print("[Pipeline] All indexes cleared")
