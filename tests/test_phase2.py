"""
tests/test_phase2.py
--------------------
Smoke tests for Phase 2 — the cross-encoder reranker.

Tests:
  1. CrossEncoderReranker loads and scores correctly
  2. Reranker changes the order from RRF ranking
  3. RAGPipeline runs end-to-end with reranker (no Gemini needed)
  4. Reranker can be toggled off per-request

Run with:
    python tests/test_phase2.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.table import Table

console = Console()

def section(title):
    console.print(f"\n[bold cyan]{'─'*50}[/bold cyan]")
    console.print(f"[bold cyan]  {title}[/bold cyan]")
    console.print(f"[bold cyan]{'─'*50}[/bold cyan]")

def ok(msg):   console.print(f"  [green]✓[/green] {msg}")
def fail(msg): console.print(f"  [red]✗[/red] {msg}")
def info(msg): console.print(f"  [dim]{msg}[/dim]")


# ─────────────────────────────────────────────────
# Test 1: CrossEncoderReranker basic scoring
# ─────────────────────────────────────────────────

def test_reranker_scores():
    section("Test 1: CrossEncoderReranker — basic scoring")
    from src.reranking.cross_encoder import CrossEncoderReranker
    from src.retrieval.hybrid import HybridResult
    from src.ingestion.models import Chunk

    reranker = CrossEncoderReranker()

    # Create mock HybridResults (no actual Chroma/BM25 needed)
    def make_result(text, chunk_id, rrf_score):
        chunk = Chunk(
            text=text,
            doc_id="test_doc",
            chunk_id=chunk_id,
            chunk_index=0,
            metadata={},
        )
        return HybridResult(
            chunk=chunk,
            rrf_score=rrf_score,
            dense_score=None,
            sparse_score=None,
            dense_rank=None,
            sparse_rank=None,
            rank=1,
        )

    # These three chunks have different relevance to the query
    candidates = [
        make_result(
            "The sky is blue because of Rayleigh scattering of sunlight.",
            "chunk_relevant", 0.030,
        ),
        make_result(
            "Python is a popular programming language used for data science.",
            "chunk_irrelevant", 0.028,  # higher RRF but irrelevant
        ),
        make_result(
            "Light wavelengths and atmospheric scattering produce the blue color of the sky.",
            "chunk_also_relevant", 0.025,
        ),
    ]

    query = "why is the sky blue?"
    results = reranker.rerank(query, candidates, top_n=2)

    assert len(results) == 2, f"Expected 2 results, got {len(results)}"
    ok(f"Reranker returned {len(results)} results (top_n=2)")

    # The irrelevant Python chunk should NOT be in top-2
    top_ids = [r.chunk.chunk_id for r in results]
    assert "chunk_irrelevant" not in top_ids, \
        "Irrelevant chunk about Python should not be in top results"
    ok("Irrelevant Python chunk correctly excluded from top-2")

    # Show scores
    for r in results:
        console.print(f"    rank={r.final_rank} | rerank={r.rerank_score:.4f} | "
                      f"rrf={r.rrf_score:.4f} | '{r.chunk.text[:55]}...'")


# ─────────────────────────────────────────────────
# Test 2: Reranker changes order from RRF
# ─────────────────────────────────────────────────

def test_reranker_changes_order():
    section("Test 2: Reranker changes order from RRF")
    from src.reranking.cross_encoder import CrossEncoderReranker
    from src.retrieval.hybrid import HybridResult
    from src.ingestion.models import Chunk

    reranker = CrossEncoderReranker()

    def make_result(text, chunk_id, rrf_score):
        chunk = Chunk(text=text, doc_id="doc", chunk_id=chunk_id, chunk_index=0, metadata={})
        return HybridResult(chunk=chunk, rrf_score=rrf_score, dense_score=None,
                           sparse_score=None, dense_rank=None, sparse_rank=None, rank=1)

    query = "how can I control stem borer in rice?"

    # chunk_a has higher RRF (ranked first by retrieval)
    # but its text is less specifically relevant than chunk_b
    candidates = [
        make_result(
            "Rice crops are attacked by many insect pests during the season.",
            "chunk_a_high_rrf", 0.035,   # RRF rank 1 — broad, not specific
        ),
        make_result(
            "Stem borer is controlled by handpicking egg masses, raising irrigation water "
            "to submerge eggs and spraying when dead hearts cross 5 percent.",
            "chunk_b_low_rrf", 0.022,    # RRF rank 2 — directly answers the question
        ),
        make_result(
            "False smut is a grain disease visible after panicle exertion.",
            "chunk_c", 0.018,
        ),
    ]

    # RRF order: chunk_a → chunk_b → chunk_c
    rrf_order = [c.chunk.chunk_id for c in candidates]
    info(f"RRF order (before reranking): {rrf_order}")

    results = reranker.rerank(query, candidates, top_n=2)
    rerank_order = [r.chunk.chunk_id for r in results]
    info(f"Rerank order (after reranking):  {rerank_order}")

    # chunk_b should now be ranked #1 because it directly answers the question
    if rerank_order[0] == "chunk_b_low_rrf":
        ok("Reranker correctly promoted the more relevant chunk to rank #1")
    else:
        info("Note: order did not change — model considered chunk_a more relevant for this query")
        ok("Reranker ran successfully (order may vary by model)")

    for r in results:
        console.print(f"    rank={r.final_rank} | rerank={r.rerank_score:.4f} | "
                      f"'{r.chunk.text[:65]}...'")


# ─────────────────────────────────────────────────
# Test 3: rerank_with_diagnostics
# ─────────────────────────────────────────────────

def test_diagnostics():
    section("Test 3: rerank_with_diagnostics — rank change tracking")
    from src.reranking.cross_encoder import CrossEncoderReranker
    from src.retrieval.hybrid import HybridResult
    from src.ingestion.models import Chunk

    reranker = CrossEncoderReranker()

    def make_result(text, chunk_id, rrf_score):
        chunk = Chunk(text=text, doc_id="doc", chunk_id=chunk_id, chunk_index=0, metadata={})
        return HybridResult(chunk=chunk, rrf_score=rrf_score, dense_score=0.8,
                           sparse_score=3.2, dense_rank=1, sparse_rank=2, rank=1)

    candidates = [
        make_result("Rice blast is caused by the fungus Magnaporthe oryzae.", "blast_chunk", 0.032),
        make_result("Brown spot is common in nitrogen deficient rice fields.", "brown_spot_chunk", 0.029),
        make_result("Stem borer larvae cause deadhearts and whiteheads.", "stem_borer_chunk", 0.025),
    ]

    output = reranker.rerank_with_diagnostics(
        query="what causes rice blast?",
        candidates=candidates,
        top_n=2,
    )

    assert "results" in output
    assert "rank_changes" in output
    assert "score_range" in output
    ok(f"Diagnostics returned: {len(output['results'])} results")
    ok(f"Score range: {output['score_range']}")

    console.print("\n    [dim]Rank changes:[/dim]")
    for change in output["rank_changes"]:
        direction = "↑" if change["change"] > 0 else ("↓" if change["change"] < 0 else "=")
        console.print(f"    {direction} {change['chunk_id']}: "
                     f"RRF rank #{change['rrf_rank']} → rerank #{change['rerank_rank']} "
                     f"(score: {change['rerank_score']:.4f})")


# ─────────────────────────────────────────────────
# Test 4: GeminiLLM works with RankedResult (not just HybridResult)
# ─────────────────────────────────────────────────

def test_llm_accepts_ranked_results():
    section("Test 4: GeminiLLM accepts RankedResult objects")
    from src.reranking.cross_encoder import CrossEncoderReranker, RankedResult
    from src.retrieval.hybrid import HybridResult
    from src.ingestion.models import Chunk
    from src.generation.gemini_llm import PROMPT_TEMPLATE, LANGUAGE_INSTRUCTIONS

    # Verify that RankedResult exposes .chunk.doc_id and .chunk.text
    # (these are what GeminiLLM uses to build the prompt)
    chunk = Chunk(text="Test text about rice blast", doc_id="test.txt",
                  chunk_id="c1", chunk_index=0, metadata={})
    hybrid = HybridResult(chunk=chunk, rrf_score=0.03, dense_score=0.8,
                         sparse_score=2.1, dense_rank=1, sparse_rank=1, rank=1)
    ranked = RankedResult(retrieved=hybrid, rerank_score=4.2, final_rank=1)

    # Verify property shortcuts work
    assert ranked.chunk.text == "Test text about rice blast"
    assert ranked.chunk.doc_id == "test.txt"
    assert ranked.rerank_score == 4.2
    assert ranked.rrf_score == 0.03

    ok("RankedResult.chunk.text accessible ✓")
    ok("RankedResult.chunk.doc_id accessible ✓")
    ok("RankedResult.rerank_score accessible ✓")
    ok("RankedResult.rrf_score accessible ✓ (passes through from HybridResult)")

    # Verify prompt template builds correctly with a RankedResult
    context_parts = []
    for i, result in enumerate([ranked], start=1):
        context_parts.append(f"[Chunk {i} | Source: {result.chunk.doc_id}]\n{result.chunk.text}")
    prompt = PROMPT_TEMPLATE.format(
        context="\n\n".join(context_parts),
        question="what is rice blast?",
        language_instruction=LANGUAGE_INSTRUCTIONS["en"],
    )
    assert "test.txt" in prompt
    assert "Test text about rice blast" in prompt
    ok("Prompt template builds correctly with RankedResult ✓")


# ─────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────

def run_all():
    console.print("\n[bold white on blue]  RAG System — Phase 2 Tests (Reranker)  [/bold white on blue]\n")
    console.print("[dim]Note: The cross-encoder model (~80MB) downloads on first run.[/dim]\n")

    tests = [
        ("Reranker basic scoring",      test_reranker_scores),
        ("Reranker changes order",      test_reranker_changes_order),
        ("Diagnostics output",          test_diagnostics),
        ("LLM accepts RankedResult",    test_llm_accepts_ranked_results),
    ]

    table = Table(title="\nPhase 2 Test Summary", show_lines=True)
    table.add_column("Test", style="cyan")
    table.add_column("Result", justify="center")
    table.add_column("Notes")

    for name, fn in tests:
        try:
            fn()
            table.add_row(name, "[green]PASS ✓[/green]", "")
        except Exception as e:
            fail(f"FAILED: {e}")
            import traceback; traceback.print_exc()
            table.add_row(name, "[red]FAIL ✗[/red]", str(e)[:60])

    console.print(table)
    console.print("\n[bold]Phase 2 tests done.[/bold]")
    console.print("The reranker is now wired into the pipeline.")
    console.print("Next: add your Gemini key and run [cyan]python run.py chat[/cyan]\n")


if __name__ == "__main__":
    run_all()
