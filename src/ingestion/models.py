"""
-----------------------
The Chunk dataclass is the core data unit that flows through the entire system.
Every other module (retrieval, reranking, evaluation) works with Chunk objects.
Defining it here avoids circular imports.
"""

from dataclasses import dataclass,field

@dataclass
class Chunk:
    """
    Represents one piece of a document after chunking.
 
    Fields:
        text        : The actual text content of this chunk
        doc_id      : Which document this came from (e.g. "python_tutorial.txt")
        chunk_id    : Unique ID for this specific chunk (e.g. "python_tutorial.txt_0")
        chunk_index : Position of this chunk within its document (0, 1, 2, ...)
        metadata    : Any extra info — chunking strategy used, source URL, page number, etc.
    """

    text:str
    doc_id:str
    chunk_id:str
    chunk_index:int
    metadata: dict = field(default_factory=dict)
 
    def __repr__(self):
        preview = self.text[:60].replace("\n", " ")
        return f"Chunk(id={self.chunk_id!r}, preview={preview!r}...)"


@dataclass
class Block:
    """
    One piece of a parsed document, before chunking.

    Fields:
        text     : The text. For tables, one table row per line.
        kind     : "text" or "table"
        metadata : Where it came from — section, page_start, page_end, etc.
    """

    text: str
    kind: str = "text"
    metadata: dict = field(default_factory=dict)
 
