"""
Loads QA pairs from data/eval/qa_pairs.json for evaluation.

Each QA pair has:
  - question:          what to ask the RAG system
  - answer:            the expected correct answer (ground truth)
  - relevant_doc_ids:  which documents should be retrieved

The runner uses these to measure whether retrieval found the right
documents and whether the generated answer matches the expected one.
"""

import json
from pathlib import Path
from typing import List


def load_qa_pairs(path: str = "data/eval/qa_pairs.json") -> List[dict]:
    """
    Load QA pairs from JSON file.

    Returns list of dicts, each with keys:
        question, answer, relevant_doc_ids
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"QA pairs file not found: {path}\n"
            f"Expected location: data/eval/qa_pairs.json"
        )

    with open(p, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    # Basic validation
    for i, pair in enumerate(pairs):
        assert "question" in pair,        f"QA pair {i} missing 'question'"
        assert "answer" in pair,          f"QA pair {i} missing 'answer'"
        assert "relevant_doc_ids" in pair, f"QA pair {i} missing 'relevant_doc_ids'"

    print(f"[Dataset] Loaded {len(pairs)} QA pairs from {path}")
    return pairs