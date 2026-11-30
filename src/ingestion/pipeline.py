"""
src/ingestion/pipeline.py
-------------------------
The ingestion pipeline: takes raw text files → chunks → embeds → indexes.

This is the WRITE path of the system.
You run this once (or when you add new documents).
The retrieval path (READ) then queries the saved indexes.

Flow:
  raw file (.pdf .md .txt .docx .csv)
      ↓
  DocumentParser  (splits into Blocks: text sections and tables)
      ↓
  Chunker  (text blocks)  /  chunk_table  (table blocks, whole rows only)
      ↓
  EmbeddingModel  (converts chunk texts → vectors)
      ↓
  FAISSRetriever.add()  (stores vectors in FAISS index)
  BM25Retriever.add()   (builds BM25 keyword index)
      ↓
  saved to disk  (data/indexes/)

If a sources.csv sits in the data folder (or any folder above a file),
its row for that file (category, publisher, region, ...) is copied into
every chunk's metadata.
"""

import csv
import time
from fnmatch import fnmatch
from pathlib import Path
from typing import List

from src.ingestion.chunker import get_chunker, chunk_table, BaseChunker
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

        # Step 2 + 3: Embed and add to both indexes
        self._index(chunks)

        elapsed = time.time() - start
        print(f"[Pipeline] Done in {elapsed:.2f}s\n")
        return chunks

    def ingest_file(self, file_path: str) -> list:
        """
        Ingest any supported file: .txt .pdf .docx .csv .md

        The parser splits the file into blocks (text sections and tables).
        Text blocks go through the normal chunker; tables are split by whole rows.
        Every chunk starts with its section heading and keeps page/section
        info plus the file's sources.csv details in its metadata.
        """
        from src.ingestion.parser import DocumentParser
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        start = time.time()
        doc_id = path.name
        print(f"\n[Pipeline] Ingesting '{doc_id}'...")

        catalog = _catalog_row(path)
        chunks = []
        for block in DocumentParser().parse(file_path):
            if block.kind == "table":
                block_chunks = chunk_table(block.text, doc_id, max_words=settings.CHUNK_SIZE)
            else:
                block_chunks = self.chunker.chunk(block.text, doc_id)
            section = block.metadata.get("section")
            for chunk in block_chunks:
                if section:
                    chunk.text = f"[{section}]\n{chunk.text}"
                chunk.metadata.update(catalog)
                chunk.metadata.update(block.metadata)
                chunk.metadata["content_type"] = block.kind
                chunks.append(chunk)

        # Give every chunk a unique id inside this file
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
            chunk.chunk_id = f"{doc_id}_{chunk.metadata['strategy']}_{i}"

        print(f"[Pipeline] Created {len(chunks)} chunks using '{type(self.chunker).__name__}'")
        if chunks:
            self._index(chunks)
        print(f"[Pipeline] Done in {time.time() - start:.2f}s\n")
        return chunks

    def ingest_folder(self, folder_path: str) -> dict:
        """
        Ingest all supported files in a folder and all its subfolders.
        Picks up: .txt .pdf .docx .csv .md
        (sources.csv is the file catalog, so it is not ingested itself.)
        Returns: Dict of {filename: num_chunks}
        """
        from src.ingestion.parser import DocumentParser
        folder = Path(folder_path)
        all_files = [
            f for f in folder.rglob("*")
            if f.suffix.lower() in DocumentParser.SUPPORTED and f.name != "sources.csv"
        ]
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

    def _index(self, chunks: List[Chunk]):
        """Embed chunk texts and add them to both indexes."""
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_many(texts)
        print(f"[Pipeline] Embedded {len(texts)} chunks → shape {embeddings.shape}")
        self.dense.add(chunks, embeddings)
        self.sparse.add(chunks)

    def clear_indexes(self):
        """Wipe all indexes — useful when starting fresh or switching chunking strategy."""
        self.dense.clear()
        self.sparse.clear()
        print("[Pipeline] All indexes cleared")


CATALOG_FIELDS = ("category", "publisher", "region", "scope", "year", "language")


def _catalog_row(path: Path) -> dict:
    """
    Find the nearest sources.csv above the file and return its row for this
    file (only the CATALOG_FIELDS). The "file" column is relative to the
    folder holding sources.csv and may use * (e.g. "pest/*.md").
    """
    path = path.resolve()
    for folder in path.parents:
        catalog = folder / "sources.csv"
        if catalog.exists():
            relative = path.relative_to(folder).as_posix()
            with open(catalog, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if fnmatch(relative, row["file"]):
                        return {k: row[k] for k in CATALOG_FIELDS if row.get(k)}
            print(f"[Pipeline] Note: {relative} is not listed in {catalog}")
            return {}
    return {}
