"""
tests/test_phase1.py
--------------------
Smoke tests for Phase 1. Run this BEFORE trying the full RAG pipeline
to verify each component works independently on your machine.

Run with:
    cd rag_system
    python tests/test_phase1.py

Each test prints PASS or FAIL with a short explanation.
You do NOT need a Gemini API key to run the first 4 tests.
"""

import sys
import os
import numpy as np

# Make sure Python can find our src/ modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Use a temp directory for indexes during tests
os.environ.setdefault("INDEX_DIR", "data/test_indexes")

from rich.console import Console
from rich.table import Table

console = Console()


def section(title: str):
    console.print(f"\n[bold cyan]{'─'*50}[/bold cyan]")
    console.print(f"[bold cyan]  {title}[/bold cyan]")
    console.print(f"[bold cyan]{'─'*50}[/bold cyan]")


def ok(msg): console.print(f"  [green]✓[/green] {msg}")
def fail(msg): console.print(f"  [red]✗[/red] {msg}")


# ─────────────────────────────────────────────────────────────
# Test 1: Chunking strategies
# ─────────────────────────────────────────────────────────────

def test_chunkers():
    section("Test 1: Chunking Strategies")
    from src.ingestion.chunker import FixedChunker, OverlapChunker, SemanticChunker

    sample_text = (
        "Rice blast is caused by the fungus Magnaporthe oryzae. "
        "Leaf blast shows spindle shaped spots with a gray center. "
        "Brown spot is common in nitrogen deficient fields. "
        "Sheath blight forms lesions on the leaf sheath. "
        "Stem borer larvae cause deadhearts and whiteheads. "
        "Brown planthopper feeding causes hopperburn. "
        "Gall midge forms a silver shoot or onion leaf. "
        "Spray only when pests cross the economic threshold level. "
    ) * 5  # repeat to have enough words

    # Fixed chunker
    fixed = FixedChunker(chunk_size=20)
    chunks = fixed.chunk(sample_text, "test_doc")
    assert len(chunks) > 0, "FixedChunker returned no chunks"
    assert all(c.doc_id == "test_doc" for c in chunks)
    ok(f"FixedChunker: {len(chunks)} chunks, first chunk_id='{chunks[0].chunk_id}'")

    # Overlap chunker
    overlap = OverlapChunker(chunk_size=20, overlap=5)
    o_chunks = overlap.chunk(sample_text, "test_doc")
    assert len(o_chunks) >= len(chunks), "Overlap should produce >= chunks than fixed"
    ok(f"OverlapChunker: {len(o_chunks)} chunks (more than fixed due to overlap)")

    # Semantic chunker (loads the embedding model — takes ~5 seconds first time)
    console.print("  [yellow]Loading embedding model for SemanticChunker (first time ~5s)...[/yellow]")
    semantic = SemanticChunker(threshold=0.5)
    s_chunks = semantic.chunk(sample_text, "test_doc")
    assert len(s_chunks) > 0, "SemanticChunker returned no chunks"
    ok(f"SemanticChunker: {len(s_chunks)} chunks")

    # All chunks have the required fields
    for c in chunks + o_chunks + s_chunks:
        assert c.text, f"Chunk {c.chunk_id} has empty text"
        assert c.chunk_id, "Chunk missing chunk_id"
        assert "strategy" in c.metadata, "Chunk missing strategy in metadata"
    ok("All chunks have text, chunk_id, and metadata")


# ─────────────────────────────────────────────────────────────
# Test 2: Embedding model
# ─────────────────────────────────────────────────────────────

def test_embedder():
    section("Test 2: Embedding Model")
    from src.ingestion.embedder import EmbeddingModel

    embedder = EmbeddingModel()
    ok(f"Model loaded, embedding dimension = {embedder.dimension}")

    # Single embedding
    vec = embedder.embed_one("What causes rice blast?")
    assert vec.shape == (embedder.dimension,), f"Expected shape ({embedder.dimension},), got {vec.shape}"
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-5, "Embedding should be unit vector"
    ok(f"embed_one: shape={vec.shape}, norm={np.linalg.norm(vec):.4f} (should be ~1.0)")

    # Batch embedding
    texts = ["Rice blast", "Brown spot", "Stem borer", "Brown planthopper"]
    vecs = embedder.embed_many(texts)
    assert vecs.shape == (4, embedder.dimension)
    ok(f"embed_many: shape={vecs.shape}")

    # Sanity check: similar texts should have higher cosine similarity
    blast_vec = embedder.embed_one("rice blast fungal leaf disease")
    spot_vec = embedder.embed_one("brown spot disease on rice leaves")
    cooking_vec = embedder.embed_one("how to bake a chocolate cake")

    blast_spot_sim = float(np.dot(blast_vec, spot_vec))
    blast_cake_sim = float(np.dot(blast_vec, cooking_vec))
    assert blast_spot_sim > blast_cake_sim, "Blast-brown spot similarity should be higher than blast-cake"
    ok(f"Similarity check: blast↔brown spot={blast_spot_sim:.3f} > blast↔cake={blast_cake_sim:.3f} ✓")


# ─────────────────────────────────────────────────────────────
# Test 3: Chroma dense retrieval
# ─────────────────────────────────────────────────────────────

def test_chroma():
    section("Test 3: Chroma Dense Retrieval")
    import shutil
    from src.ingestion.chunker import OverlapChunker
    from src.ingestion.embedder import EmbeddingModel
    from src.retrieval.dense import ChromaRetriever

    # Use isolated test directory
    test_dir = "data/test_indexes"
    shutil.rmtree(test_dir, ignore_errors=True)

    embedder = EmbeddingModel()
    retriever = ChromaRetriever(index_dir=test_dir)

    # Create and embed some chunks
    chunker = OverlapChunker(chunk_size=50, overlap=10)
    sample = (
        "Stem borer larvae bore into the stem and cause deadhearts in young plants. "
        "Raise the irrigation water to submerge stem borer egg masses. "
        "Brown planthopper sucks sap and causes hopperburn in dense crops. "
        "False smut turns rice grains into orange and greenish black spore balls. "
        "Golden apple snails damage young seedlings in the first weeks after transplanting. "
    )
    chunks = chunker.chunk(sample, "test_chroma_doc")
    embeddings = embedder.embed_many([c.text for c in chunks])
    retriever.add(chunks, embeddings)
    ok(f"Indexed {len(chunks)} chunks into Chroma")

    # Retrieve
    query_vec = embedder.embed_one("how to manage stem borer?")
    results = retriever.retrieve(query_vec, top_k=3)
    assert len(results) > 0, "Chroma returned no results"
    assert results[0].score >= results[-1].score, "Results should be sorted by score"
    ok(f"Retrieved {len(results)} results. Top score: {results[0].score:.4f}")
    ok(f"Top chunk preview: '{results[0].chunk.text[:80]}...'")

    shutil.rmtree(test_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────
# Test 4: BM25 sparse retrieval
# ─────────────────────────────────────────────────────────────

def test_bm25():
    section("Test 4: BM25 Sparse Retrieval")
    import shutil
    from src.ingestion.chunker import FixedChunker
    from src.retrieval.sparse import BM25Retriever

    test_dir = "data/test_indexes"
    shutil.rmtree(test_dir, ignore_errors=True)

    retriever = BM25Retriever(index_dir=test_dir)
    chunker = FixedChunker(chunk_size=50)

    sample = (
        "Rice blast is a fungal disease that forms spindle shaped leaf spots. "
        "Bacterial blight is caused by Xanthomonas oryzae and shows kresek in seedlings. "
        "Tungro is a virus disease spread by the green leafhopper. "
        "Rice hispa adults scrape the upper leaf surface leaving white streaks. "
    )
    chunks = chunker.chunk(sample, "test_bm25_doc")
    retriever.add(chunks)
    ok(f"Built BM25 index with {len(chunks)} chunks")

    results = retriever.retrieve("rice blast fungal disease", top_k=3)
    assert len(results) > 0, "BM25 returned no results"
    ok(f"BM25 retrieved {len(results)} results. Top score: {results[0].score:.4f}")
    ok(f"Top chunk: '{results[0].chunk.text[:80]}...'")

    shutil.rmtree(test_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────
# Test 5: Hybrid RRF fusion
# ─────────────────────────────────────────────────────────────

def test_hybrid():
    section("Test 5: Hybrid Retrieval (RRF Fusion)")
    import shutil
    from src.ingestion.chunker import OverlapChunker
    from src.ingestion.embedder import EmbeddingModel
    from src.retrieval.dense import ChromaRetriever
    from src.retrieval.sparse import BM25Retriever
    from src.retrieval.hybrid import HybridRetriever

    test_dir = "data/test_indexes_hybrid"
    shutil.rmtree(test_dir, ignore_errors=True)

    embedder = EmbeddingModel()
    dense = ChromaRetriever(index_dir=test_dir)
    sparse = BM25Retriever(index_dir=test_dir)
    hybrid = HybridRetriever(dense, sparse)

    chunker = OverlapChunker(chunk_size=40, overlap=8)
    sample = (
        "Retrieval Augmented Generation combines retrieval with language model generation. "
        "Vector databases store document embeddings for semantic similarity search. "
        "BM25 is a classic keyword search algorithm based on term frequency. "
        "Hybrid search combines dense and sparse retrieval for better results. "
        "Reciprocal Rank Fusion merges rankings from multiple retrieval systems. "
    )
    chunks = chunker.chunk(sample, "hybrid_test_doc")
    embeddings = embedder.embed_many([c.text for c in chunks])
    dense.add(chunks, embeddings)
    sparse.add(chunks)
    ok(f"Built both indexes with {len(chunks)} chunks")

    query = "how does hybrid retrieval work?"
    query_vec = embedder.embed_one(query)
    results = hybrid.retrieve(query=query, query_embedding=query_vec, top_k=3)

    assert len(results) > 0, "Hybrid returned no results"
    assert results[0].rrf_score >= results[-1].rrf_score, "Should be sorted by RRF score"

    ok(f"Hybrid retrieved {len(results)} results")
    for r in results:
        dense_info  = f"dense_rank={r.dense_rank}"  if r.dense_rank  else "not in dense"
        sparse_info = f"sparse_rank={r.sparse_rank}" if r.sparse_rank else "not in sparse"
        console.print(f"    rrf={r.rrf_score:.5f} | {dense_info} | {sparse_info}")
        console.print(f"    preview: '{r.chunk.text[:70]}...'")

    shutil.rmtree(test_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────
# Test 6: Ingestion pipeline
# ─────────────────────────────────────────────────────────────

def test_ingestion_pipeline():
    section("Test 6: Full Ingestion Pipeline")
    import shutil
    from pathlib import Path
    from src.ingestion.pipeline import IngestionPipeline
    from src.retrieval.dense import ChromaRetriever
    from src.retrieval.sparse import BM25Retriever

    # Own folder, not used by earlier tests (Chroma keeps a deleted folder open)
    test_dir = "data/test_indexes_pipeline"
    shutil.rmtree(test_dir, ignore_errors=True)
    sample = Path(test_dir) / "rice_sample.txt"
    sample.parent.mkdir(parents=True)
    sample.write_text(
        "Rice blast is caused by the fungus Magnaporthe oryzae. "
        "It produces spindle-shaped spots with grey centres on the leaves. "
        "Avoid excess nitrogen and grow resistant varieties to manage it.",
        encoding="utf-8",
    )

    pipeline = IngestionPipeline(
        dense_retriever=ChromaRetriever(index_dir=test_dir),
        sparse_retriever=BM25Retriever(index_dir=test_dir),
    )
    chunks = pipeline.ingest_file(str(sample))

    assert len(chunks) > 0, "Pipeline returned no chunks"
    ok(f"Ingested {sample.name} → {len(chunks)} chunks")
    ok(f"Sample chunk: '{chunks[0].text[:80]}...'")

    shutil.rmtree(test_dir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────

def run_all():
    console.print("\n[bold white on blue]  RAG System — Phase 1 Smoke Tests  [/bold white on blue]\n")

    tests = [
        ("Chunking", test_chunkers),
        ("Embedder", test_embedder),
        ("Chroma", test_chroma),
        ("BM25", test_bm25),
        ("Hybrid RRF", test_hybrid),
        ("Ingestion Pipeline", test_ingestion_pipeline),
    ]

    table = Table(title="\nTest Summary", show_lines=True)
    table.add_column("Test", style="cyan")
    table.add_column("Result", justify="center")
    table.add_column("Notes")

    for name, test_fn in tests:
        try:
            test_fn()
            table.add_row(name, "[green]PASS ✓[/green]", "")
        except Exception as e:
            fail(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
            table.add_row(name, "[red]FAIL ✗[/red]", str(e)[:60])

    console.print(table)
    console.print("\n[bold]All component tests done.[/bold]")
    console.print("Next step: add your Gemini API key to .env and run [cyan]python run.py[/cyan]\n")


if __name__ == "__main__":
    run_all()
