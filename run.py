"""
run.py
------
Single entry point for the entire RAG system.
 
Usage:
    python run.py ingest              # ingest all files in data/raw/ (uses config.py strategy)
    python run.py ingest --strategy semantic  # override strategy just for this run
    python run.py ingest --file path  # ingest one specific file
    python run.py server              # start the FastAPI server
    python run.py chat                # interactive CLI chat (no server needed)
    python run.py evaluate            # run evaluation across all configs
    python run.py failures hybrid     # show failed queries for a config
    python run.py test                # run smoke tests
    python run.py clear               # wipe all indexes
"""

import sys
import os 
os.environ["USE_HUB_KERNELS"] = "0" 

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def cmd_ingest(file_path=None, strategy=None):
    from src.ingestion.pipeline import IngestionPipeline
    from src.ingestion.chunker import get_chunker
    from config import settings

    if strategy: 
        valid = ["fixed","overlap","semantic"]
        if strategy not in valid:
            print(f"Unknown strategy '{strategy}'. Choose from valid ")
            return
        
        chunker = get_chunker(strategy=strategy, chunk_size=settings.CHUNK_SIZE, overlap=settings.CHUNK_OVERLAP)
        print(f"Using chunking strategy: {strategy} (CLI override)")
        pipeline = IngestionPipeline(chunker=chunker)
    else:
        print(f"Using chunking strategy: {settings.CHUNKING_STRATEGY} (from config)")
        pipeline = IngestionPipeline()

    if file_path:
        print(f"Ingesting single file: {file_path}")
        chunks = pipeline.ingest_file(file_path)
        print(f"Done. {len(chunks)} chunks indexed.")
    else:
        print("Ingesting all supported files from data/raw/ (including subfolders) ...")
        results = pipeline.ingest_folder("data/raw")
        for filename, num_chunks in results.items():
            print(f"  {filename}: {num_chunks} chunks")

def cmd_server():
    """Start the FastAPI server."""
    import uvicorn
    print("Starting FastAPI server at http://localhost:8000")
    print("Open http://localhost:8000/docs for interactive API docs\n")
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # set True during dev if you want auto-reload
    )

def cmd_chat():
    """
    Simple interactive CLI chat — useful for quick testing without
    starting the full server. Uses the RAG pipeline directly.
    """

    from src.rag_pipeline import RAGPipeline
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown

    console = Console()
    console.print(Panel("[bold cyan]RAG Chat CLI[/bold cyan]\nType your question. Press Ctrl+C to quit."))

    pipeline = RAGPipeline()
    while True:
        try:
            question = input("\n[You] ").strip()
            if not question:
                continue
 
            console.print("[dim]Retrieving and generating...[/dim]")
            response = pipeline.query(question)
 
            # Print answer
            console.print(Panel(
                Markdown(response.answer),
                title="[green]Answer[/green]",
                border_style="green",
            ))
 
            # Print sources
            console.print(f"[dim]Latency: {response.latency_ms}ms | Sources:[/dim]")
            for i, src in enumerate(response.sources, 1):
                console.print(f"  [dim]{i}. {src.doc_id} (rrf={src.rrf_score:.5f})[/dim]")
                console.print(f"     [dim]{src.text[:100]}...[/dim]")
 
            # Simple feedback
            fb = input("\n  Was this helpful? (y/n/skip): ").strip().lower()
            if fb in ("y", "n"):
                from src.feedback.store import FeedbackStore
                FeedbackStore().log_feedback(
                    query_log_id=response.query_log_id,
                    query=response.query,
                    answer=response.answer,
                    is_positive=(fb == "y"),
                )
                console.print("  [dim]Feedback saved.[/dim]")
 
        except KeyboardInterrupt:
            console.print("\n[yellow]Bye![/yellow]")
            break

def cmd_test():
    """Run phase one test"""
    import subprocess
    subprocess.run([sys.executable, "tests/test_phase1.py"])

def cmd_evaluate():
    """Run the evaluation framework across all configs."""
    from src.evaluation.runner import EvalRunner
    from src.evaluation.dataset import load_qa_pairs
 
    print("Loading QA pairs and running evaluation...")
    print("NOTE: This does NOT call the Gemini API — retrieval-only evaluation.\n")
 
    runner = EvalRunner()
    qa_pairs = load_qa_pairs()
    runner.compare_all(qa_pairs)

def cmd_failures(config: str = "hybrid+rerank"):
    """Show which queries failed retrieval for a given config."""
    from src.evaluation.runner import EvalRunner
    from src.evaluation.dataset import load_qa_pairs
 
    runner = EvalRunner()
    qa_pairs = load_qa_pairs()
    summary = runner.run_config(config, qa_pairs)
    runner.show_failures(summary) 

def cmd_clear():
    """Wipes out all the stored indexes"""
    from src.ingestion.pipeline import IngestionPipeline
    confirm = input("This will clear all indexes. Are you sure to delete ? (yes/no) ")
    if confirm.strip().lower() == "yes":
        pipeline = IngestionPipeline()
        pipeline.clear_indexes()
        print("Index cleared")
    else: 
        print("Cancelled")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0) 

    command = sys.argv[1]

    if command == "ingest":
        file_arg = None
        strategy_arg = None
        if "--file" in sys.argv:
            idx = sys.argv.index("--file")
            file_arg = sys.argv[idx + 1]
        if "--strategy" in sys.argv:
            idx = sys.argv.index("--strategy")
            strategy_arg = sys.argv[idx + 1]
        cmd_ingest(file_arg, strategy_arg)
 
    elif command == "server":
        cmd_server()
 
    elif command == "chat":
        cmd_chat()
 
    elif command == "evaluate":
        cmd_evaluate()
 
    elif command == "failures":
        config_arg = sys.argv[2] if len(sys.argv) > 2 else "hybrid+rerank"
        cmd_failures(config_arg)
 
    elif command == "test":
        cmd_test()
 
    elif command == "clear":
        cmd_clear()
 
    else:
        print(f"Unknown command: '{command}'")
        print(__doc__)
        sys.exit(1)