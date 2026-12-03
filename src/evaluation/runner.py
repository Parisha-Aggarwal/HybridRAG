"""
Runs the RAG system across multiple configurations and produces
a side-by-side comparison table.

Configurations compared:
  1. dense_only        — Chroma vector search, no BM25, no reranker
  2. sparse_only       — BM25 keyword search only, no Chroma, no reranker
  3. hybrid            — Chroma + BM25 + RRF fusion, no reranker
  4. hybrid+rerank     — Chroma + BM25 + RRF + cross-encoder reranker  ← best

This comparison table is the main output for your resume:
  "Hybrid+rerank improved Recall@5 by X% over dense-only baseline"

Usage:
    python run.py evaluate
"""

import time
from typing import List, Optional

from rich.console import Console
from rich.table import Table
from rich import box

from src.ingestion.embedder import EmbeddingModel
from src.retrieval.dense import ChromaRetriever
from src.retrieval.sparse import BM25Retriever
from src.retrieval.hybrid import HybridRetriever
from src.reranking.cross_encoder import CrossEncoderReranker
from src.evaluation.metrics import (
    SingleResult, EvalSummary,
    compute_hit, compute_recall_at_k, compute_mrr,
    compute_faithfulness, compute_answer_similarity,
    aggregate,
)
from src.evaluation.dataset import load_qa_pairs
from config import settings

console = Console()


class EvalRunner:
    """
    Runs evaluation across all retrieval configurations.
    Does NOT call the LLM during retrieval-only evaluation to save
    API costs — LLM is only called when evaluate_with_llm=True.
    """

    def __init__(self):
        console.print("[Eval] Loading shared components...")
        self.embedder  = EmbeddingModel()
        self.dense     = ChromaRetriever()
        self.sparse    = BM25Retriever()
        self.hybrid    = HybridRetriever(self.dense, self.sparse)
        self.reranker  = CrossEncoderReranker()
        console.print("[Eval] Ready.\n")

    # ── Single-query evaluation ─────────────────────────────────

    def _eval_one_retrieval(
        self,
        question: str,
        expected_answer: str,
        expected_doc_ids: List[str],
        config: str,
        top_k: int,
        top_n: int,
    ) -> SingleResult:
        """
        Evaluate one query under one config.
        Returns a SingleResult with retrieval metrics.
        LLM generation is skipped here (uses expected answer as proxy).
        """
        start = time.perf_counter()
        query_embedding = self.embedder.embed_one(question)

        # ── Run the right retriever based on config ─────────────
        if config == "dense_only":
            dense_results = self.dense.retrieve(query_embedding, top_k=top_k)
            retrieved_doc_ids = [r.chunk.doc_id for r in dense_results]
            context_texts     = [r.chunk.text   for r in dense_results[:top_n]]

        elif config == "sparse_only":
            sparse_results = self.sparse.retrieve(question, top_k=top_k)
            retrieved_doc_ids = [r.chunk.doc_id for r in sparse_results]
            context_texts     = [r.chunk.text   for r in sparse_results[:top_n]]

        elif config == "hybrid":
            hybrid_results = self.hybrid.retrieve(question, query_embedding, top_k=top_k)
            retrieved_doc_ids = [r.chunk.doc_id for r in hybrid_results]
            context_texts     = [r.chunk.text   for r in hybrid_results[:top_n]]

        elif config == "hybrid+rerank":
            hybrid_results = self.hybrid.retrieve(question, query_embedding, top_k=top_k)
            ranked_results = self.reranker.rerank(question, hybrid_results, top_n=top_n)
            retrieved_doc_ids = [r.chunk.doc_id for r in ranked_results]
            context_texts     = [r.chunk.text   for r in ranked_results]

        else:
            raise ValueError(f"Unknown config: {config}")

        latency_ms = (time.perf_counter() - start) * 1000

        # ── Compute retrieval metrics ────────────────────────────
        hit        = compute_hit(expected_doc_ids, retrieved_doc_ids)
        recall     = compute_recall_at_k(expected_doc_ids, retrieved_doc_ids)
        mrr        = compute_mrr(expected_doc_ids, retrieved_doc_ids)

        # ── Faithfulness: does context contain the expected answer? ─
        # Since we skip LLM here, we use the expected_answer as a proxy
        # to check whether the retrieved context actually contains the
        # information needed to answer the question.
        faithfulness = compute_faithfulness(expected_answer, context_texts)

        return SingleResult(
            question=question,
            expected_doc_ids=expected_doc_ids,
            retrieved_doc_ids=retrieved_doc_ids,
            answer=expected_answer,       # proxy — no LLM call
            expected_answer=expected_answer,
            hit=hit,
            recall_at_k=recall,
            mrr=mrr,
            faithfulness=faithfulness,
            answer_similarity=1.0,        # same string, trivially 1.0
            latency_ms=latency_ms,
        )

    # ── Full config evaluation ───────────────────────────────────

    def run_config(
        self,
        config: str,
        qa_pairs: List[dict],
        top_k: int = 10,
        top_n: int = 4,
    ) -> EvalSummary:
        """
        Run all QA pairs under one configuration.
        Shows a progress indicator so you know it's working.
        """
        console.print(f"[Eval] Running config: [bold cyan]{config}[/bold cyan] "
                      f"({len(qa_pairs)} queries)...")
        results = []

        for i, pair in enumerate(qa_pairs, 1):
            result = self._eval_one_retrieval(
                question=pair["question"],
                expected_answer=pair["answer"],
                expected_doc_ids=pair["relevant_doc_ids"],
                config=config,
                top_k=top_k,
                top_n=top_n,
            )
            results.append(result)

            # Progress dot every 5 queries
            if i % 5 == 0:
                console.print(f"  {i}/{len(qa_pairs)} done...", end="\r")

        summary = aggregate(results, config_name=config)
        console.print(f"  [green]✓[/green] {config} complete — "
                      f"hit_rate={summary.hit_rate:.3f}, "
                      f"mrr={summary.mrr:.3f}, "
                      f"mean_latency={summary.mean_latency_ms:.1f}ms")
        return summary

    # ── Compare all configs ──────────────────────────────────────

    def compare_all(
        self,
        qa_pairs: List[dict] = None,
        top_k: int = 10,
        top_n: int = 4,
    ) -> List[EvalSummary]:
        """
        Run all 4 configurations and print a comparison table.

        This is the main method — call this and it produces:
          1. A rich terminal table
          2. A saved results JSON
          3. The improvement percentages for your README
        """
        if qa_pairs is None:
            qa_pairs = load_qa_pairs()

        configs = ["dense_only", "sparse_only", "hybrid", "hybrid+rerank"]
        summaries = []

        console.print(f"\n[bold]Running evaluation across {len(configs)} configurations[/bold]")
        console.print(f"Dataset: {len(qa_pairs)} QA pairs | top_k={top_k} | top_n={top_n}\n")

        for config in configs:
            summary = self.run_config(config, qa_pairs, top_k=top_k, top_n=top_n)
            summaries.append(summary)

        self._print_comparison_table(summaries)
        self._print_improvements(summaries)
        self._save_results(summaries)

        return summaries

    # ── Display helpers ──────────────────────────────────────────

    def _print_comparison_table(self, summaries: List[EvalSummary]):
        """Prints a nicely formatted comparison table in the terminal."""
        table = Table(
            title="\nRAG System — Configuration Comparison",
            box=box.ROUNDED,
            show_lines=True,
        )

        # Columns
        table.add_column("Config",          style="cyan",   no_wrap=True)
        table.add_column("Hit Rate",        justify="right", style="green")
        table.add_column("Recall@K",        justify="right", style="green")
        table.add_column("MRR",             justify="right", style="yellow")
        table.add_column("Faithfulness",    justify="right", style="blue")
        table.add_column("Mean Latency",    justify="right", style="magenta")
        table.add_column("P95 Latency",     justify="right", style="magenta")

        for s in summaries:
            table.add_row(
                s.config_name,
                f"{s.hit_rate:.3f}",
                f"{s.recall_at_k:.3f}",
                f"{s.mrr:.3f}",
                f"{s.mean_faithfulness:.3f}",
                f"{s.mean_latency_ms:.0f}ms",
                f"{s.p95_latency_ms:.0f}ms",
            )

        console.print(table)

    def _print_improvements(self, summaries: List[EvalSummary]):
        """
        Computes and prints improvement percentages vs dense_only baseline.
        These are the numbers that go in your README.
        """
        baseline = next((s for s in summaries if s.config_name == "dense_only"), None)
        best     = next((s for s in summaries if s.config_name == "hybrid+rerank"), None)

        if not baseline or not best:
            return

        console.print("\n[bold]Key improvements (hybrid+rerank vs dense_only baseline):[/bold]")

        def pct_change(new, old):
            if old == 0:
                return "N/A"
            change = (new - old) / old * 100
            sign = "+" if change >= 0 else ""
            return f"{sign}{change:.1f}%"

        console.print(f"  Hit Rate:     {baseline.hit_rate:.3f} → {best.hit_rate:.3f}  "
                      f"[green]{pct_change(best.hit_rate, baseline.hit_rate)}[/green]")
        console.print(f"  MRR:          {baseline.mrr:.3f} → {best.mrr:.3f}  "
                      f"[green]{pct_change(best.mrr, baseline.mrr)}[/green]")
        console.print(f"  Faithfulness: {baseline.mean_faithfulness:.3f} → "
                      f"{best.mean_faithfulness:.3f}  "
                      f"[green]{pct_change(best.mean_faithfulness, baseline.mean_faithfulness)}[/green]")
        console.print(f"  Latency:      {baseline.mean_latency_ms:.0f}ms → "
                      f"{best.mean_latency_ms:.0f}ms  "
                      f"(reranker adds overhead — expected tradeoff)\n")

    def _save_results(self, summaries: List[EvalSummary]):
        """Save results to JSON so you can reference them later."""
        import json
        from pathlib import Path

        Path("data/eval").mkdir(parents=True, exist_ok=True)
        output = []
        for s in summaries:
            output.append({
                "config": s.config_name,
                "num_queries": s.num_queries,
                "hit_rate": round(s.hit_rate, 4),
                "recall_at_k": round(s.recall_at_k, 4),
                "mrr": round(s.mrr, 4),
                "mean_faithfulness": round(s.mean_faithfulness, 4),
                "mean_latency_ms": round(s.mean_latency_ms, 1),
                "p95_latency_ms": round(s.p95_latency_ms, 1),
            })

        path = "data/eval/results.json"
        with open(path, "w") as f:
            json.dump(output, f, indent=2)
        console.print(f"[dim]Results saved to {path}[/dim]")

    # ── Failure analysis ─────────────────────────────────────────

    def show_failures(self, summary: EvalSummary, limit: int = 5):
        """
        Shows queries where retrieval failed (hit=False).
        Useful for understanding where to improve chunking or add more documents.
        """
        failures = [r for r in summary.individual_results if not r.hit]
        if not failures:
            console.print(f"[green]No failures for config '{summary.config_name}'![/green]")
            return

        console.print(f"\n[bold red]Failures for '{summary.config_name}' "
                      f"({len(failures)} of {summary.num_queries}):[/bold red]")

        for r in failures[:limit]:
            console.print(f"\n  Q: [yellow]{r.question}[/yellow]")
            console.print(f"  Expected docs: {r.expected_doc_ids}")
            console.print(f"  Retrieved docs: {r.retrieved_doc_ids[:3]}")
