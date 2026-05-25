"""
src/ingestion/parser.py
------------------------
Converts different file formats to plain text before chunking.

This is the ONLY place in the entire system that knows about file formats.
Everything after this (chunker, embedder, FAISS, BM25) just sees plain text
and works identically regardless of whether the source was a PDF or a Word doc.

Supported formats:
    .txt   — plain text, no parsing needed
    .pdf   — requires: pip install pypdf
    .docx  — requires: pip install python-docx
    .csv   — built into Python (csv module)
    .md    — plain text, same as .txt

Adding a new format:
    1. Add an elif block in to_text() below
    2. Install the required library
    3. That's it — nothing else in the pipeline changes
"""

from pathlib import Path


class DocumentParser:
    """
    Converts any supported file to a plain text string.
    
    Usage:
        parser = DocumentParser()
        text = parser.to_text("my_report.pdf")
        # now pass text to chunker as normal
    """

    # Maps file extension → which method handles it
    SUPPORTED = {".txt", ".pdf", ".docx", ".csv", ".md"}

    def to_text(self, file_path: str) -> str:
        """
        Main method — detects file type and calls the right parser.
        Always returns a plain string no matter what the input was.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()

        if ext not in self.SUPPORTED:
            raise ValueError(
                f"Unsupported file type: '{ext}'\n"
                f"Supported: {self.SUPPORTED}\n"
                f"To add support: add a parser in src/ingestion/parser.py"
            )

        if ext == ".txt" or ext == ".md":
            return self._parse_txt(path)
        elif ext == ".pdf":
            return self._parse_pdf(path)
        elif ext == ".docx":
            return self._parse_docx(path)
        elif ext == ".csv":
            return self._parse_csv(path)

    # ── Individual parsers ──────────────────────────────────────

    def _parse_txt(self, path: Path) -> str:
        """Plain text — just read it directly."""
        return path.read_text(encoding="utf-8")

    def _parse_pdf(self, path: Path) -> str:
        """
        Extract text from PDF using pypdf.
        Install: pip install pypdf

        Limitation: scanned PDFs (images of text) return empty strings.
        For scanned PDFs you'd need OCR (pytesseract) — out of scope here.
        """
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError(
                "pypdf is required for PDF parsing.\n"
                "Install it: pip install pypdf"
            )

        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())

        full_text = "\n\n".join(pages)

        if not full_text.strip():
            raise ValueError(
                f"No text extracted from {path.name}.\n"
                "This may be a scanned PDF (image-based). "
                "Text-based PDFs work fine."
            )

        return full_text

    def _parse_docx(self, path: Path) -> str:
        """
        Extract text from Word documents using python-docx.
        Install: pip install python-docx

        Extracts paragraph text in order.
        Tables, headers, and footers are included as paragraphs.
        Images are skipped (no text content).
        """
        try:
            from docx import Document
        except ImportError:
            raise ImportError(
                "python-docx is required for Word document parsing.\n"
                "Install it: pip install python-docx"
            )

        doc = Document(str(path))
        paragraphs = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:                    # skip empty paragraphs
                paragraphs.append(text)

        return "\n\n".join(paragraphs)

    def _parse_csv(self, path: Path) -> str:
        """
        Convert CSV to readable text.
        
        Strategy: convert each row into a sentence like:
            "Column1 is Value1. Column2 is Value2."
        
        This works better for RAG than raw CSV because:
        - The chunker can split on sentence boundaries
        - The embedder understands natural language, not comma-separated values
        - Queries like "what is the revenue for Q3?" match against sentences
        
        Example:
            Quarter, Revenue, Growth
            Q1, 1.2M, 12%
        Becomes:
            "Quarter is Q1. Revenue is 1.2M. Growth is 12%."
        """
        import csv

        rows = []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert each row to "Key is Value. Key is Value." format
                sentence = ". ".join(
                    f"{key.strip()} is {value.strip()}"
                    for key, value in row.items()
                    if value and value.strip()
                )
                if sentence:
                    rows.append(sentence + ".")

        if not rows:
            raise ValueError(f"No data found in CSV: {path.name}")

        return "\n\n".join(rows)
