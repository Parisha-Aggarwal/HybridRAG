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
  ChromaRetriever.add() (stores vectors + text + metadata in Chroma)
  BM25Retriever.add()   (builds BM25 keyword index)
      ↓
  saved to disk  (data/indexes/)

If a sources.csv sits in the data folder (or any folder above a file),
its row for that file (category, publisher, region, ...) is copied into
every chunk's metadata.

Every ingested file gets a fingerprint in data/indexes/ingested.json
(hash of its content + its sources.csv row + chunker/embedding settings).
A folder ingest skips files whose fingerprint has not changed.
"""

import csv
import hashlib
import json
import time
from fnmatch import fnmatch
from pathlib import Path
from typing import List

from src.ingestion.chunker import get_chunker, chunk_table, BaseChunker
from src.ingestion.embedder import EmbeddingModel
from src.ingestion.models import Chunk
from src.retrieval.dense import ChromaRetriever
from src.retrieval.sparse import BM25Retriever
from src.retrieval.topics import find_topics
from config import settings


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow.
    """

    def __init__(
        self,
        chunker: BaseChunker = None,
        embedder: EmbeddingModel = None,
        dense_retriever: ChromaRetriever = None,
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
        self.dense = dense_retriever or ChromaRetriever()
        self.sparse = sparse_retriever or BM25Retriever()
        self.record_path = Path(self.dense.index_dir) / "ingested.json"

    def ingest_text(self, text: str, doc_id: str, metadata: dict = None) -> List[Chunk]:
        """
        Ingest a single document given as a string.

        Args:
            text:     Full document text
            doc_id:   A unique name/ID for this document (e.g. "rice_blast_notes.txt")
            metadata: Optional catalog details (same fields as sources.csv:
                      category, publisher, region, scope, year, language).
                      Other keys are ignored.

        Returns:
            List of Chunk objects that were indexed
        """
        start = time.time()
        print(f"\n[Pipeline] Ingesting '{doc_id}'...")

        # Step 1: Chunk the document
        chunks = self.chunker.chunk(text, doc_id)
        catalog = {k: v for k, v in (metadata or {}).items() if k in CATALOG_FIELDS and v}
        for chunk in chunks:
            chunk.metadata.update(catalog)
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
        The sources.csv "skip_pages" column leaves content out of the index:
        "all" skips the file, "1-2" or "1,3" skips those PDF pages
        (used to keep the banned-pesticide lists out of answers).
        """
        from src.ingestion.parser import DocumentParser
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        start = time.time()
        doc_id = path.name
        print(f"\n[Pipeline] Ingesting '{doc_id}'...")

        row = _catalog_row(path)
        skip = row.get("skip_pages", "").strip().lower()
        if skip == "all":
            print(f"[Pipeline] Skipped '{doc_id}' (skip_pages=all in sources.csv)")
            self.dense.remove(doc_id)      # drop it if an older ingest indexed it
            self.sparse.remove(doc_id)
            self._mark_ingested(doc_id, self._fingerprint(path, row))
            return []
        catalog = {k: row[k] for k in CATALOG_FIELDS if row.get(k)}
        chunks = []
        for block in DocumentParser().parse(file_path, _page_numbers(skip)):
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
        # Recorded only after both indexes are updated, so a crash means a retry next time
        self._mark_ingested(doc_id, self._fingerprint(path, row))
        print(f"[Pipeline] Done in {time.time() - start:.2f}s\n")
        return chunks

    def ingest_folder(self, folder_path: str, force: bool = False) -> dict:
        """
        Ingest all supported files in a folder and all its subfolders.
        Picks up: .txt .pdf .docx .csv .md
        (sources.csv is the file catalog, so it is not ingested itself.)
        Files whose fingerprint is unchanged since the last ingest are skipped,
        unless force=True.
        Returns: Dict of {filename: num_chunks} for the files ingested in this run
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
        record = self._load_record()
        results = {}
        unchanged = 0
        for file in sorted(all_files):
            try:
                if not force and record.get(file.name) == self._fingerprint(file, _catalog_row(file)):
                    unchanged += 1
                    continue
                chunks = self.ingest_file(str(file))
                results[file.name] = len(chunks)
            except Exception as e:
                print(f"[Pipeline] Skipping {file.name}: {e}")
        print(f"\n[Pipeline] Ingested {len(results)} files, {sum(results.values())} total chunks"
              f" ({unchanged} unchanged files skipped)")
        return results

    def _index(self, chunks: List[Chunk]):
        """Tag each chunk with its pest/disease topics, embed, and add to both indexes."""
        for chunk in chunks:
            topics = find_topics(chunk.text)
            if topics:
                chunk.metadata["topics"] = topics
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_many(texts)
        print(f"[Pipeline] Embedded {len(texts)} chunks → shape {embeddings.shape}")
        self.dense.add(chunks, embeddings)
        self.sparse.add(chunks)

    def clear_indexes(self):
        """Wipe all indexes — useful when starting fresh or switching chunking strategy."""
        self.dense.clear()
        self.sparse.clear()
        if self.record_path.exists():
            self.record_path.unlink()
        print("[Pipeline] All indexes cleared")

    def _fingerprint(self, path: Path, row: dict) -> str:
        """Hash of the file content, its sources.csv row and the chunker/embedding settings."""
        chunker_settings = {k: v for k, v in vars(self.chunker).items()
                            if not k.startswith("_")}
        h = hashlib.sha256(path.read_bytes())
        h.update(json.dumps({
            "catalog_row": row,
            "chunker": type(self.chunker).__name__,
            "chunker_settings": chunker_settings,
            "embedding_model": self.embedder.model_name,
        }, sort_keys=True, default=str).encode("utf-8"))
        return h.hexdigest()

    def _load_record(self) -> dict:
        if self.record_path.exists():
            return json.loads(self.record_path.read_text(encoding="utf-8"))
        return {}

    def _mark_ingested(self, doc_id: str, fingerprint: str):
        record = self._load_record()
        record[doc_id] = fingerprint
        self.record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")


CATALOG_FIELDS = ("category", "publisher", "region", "scope", "year", "language")


def _catalog_row(path: Path) -> dict:
    """
    Find the nearest sources.csv above the file and return its row for this
    file. The "file" column is relative to the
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
                        return {k: v for k, v in row.items() if v}
            print(f"[Pipeline] Note: {relative} is not listed in {catalog}")
            return {}
    return {}


def _page_numbers(spec: str) -> set:
    """"1-2,5" -> {1, 2, 5}. Empty string -> empty set."""
    pages = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        start, _, end = part.partition("-")
        pages.update(range(int(start), int(end or start) + 1))
    return pages
