"""
src/ingestion/parser.py
------------------------
Converts different file formats into Blocks before chunking.

This is the ONLY place in the entire system that knows about file formats.

parse(path)   -> list of Blocks (text or table), each with section + page info
to_text(path) -> one plain string (all blocks joined), kept for simple use

Supported formats:
    .txt   — plain text, no parsing needed
    .pdf   — requires: pip install pymupdf
             keeps page numbers and section headings, drops running
             page headers/footers, turns each table row into "Column: value; Column: value"
    .docx  — requires: pip install python-docx
    .csv   — built into Python (csv module)
    .md    — keeps headings, reads the "---" front matter (title, source_url),
             turns tables into "Column: value" rows and photo-caption rows
             into "Photo captions: ...", drops the fact-sheet credit lines

Adding a new format:
    1. Add an elif block in parse() below
    2. Install the required library
    3. That's it — nothing else in the pipeline changes
"""

import re
from collections import Counter
from typing import List

from src.ingestion.models import Block

from pathlib import Path

# Credit/feedback lines at the end of the IRRI fact sheets — not crop information
MD_FOOTER = re.compile(r"^\**(content experts?:|contributors:|developed with input from|did this page help you)",
                       re.I)


class DocumentParser:
    """
    Converts any supported file into Blocks (or one plain string).

    Usage:
        parser = DocumentParser()
        blocks = parser.parse("my_report.pdf")
        text = parser.to_text("my_report.pdf")
    """

    # Maps file extension → which method handles it
    SUPPORTED = {".txt", ".pdf", ".docx", ".csv", ".md"}

    def parse(self, file_path: str, skip_pages=()) -> List[Block]:
        """
        Main method — detects file type and calls the right parser.
        Always returns a list of Blocks no matter what the input was.
        skip_pages: PDF page numbers (1-based) to leave out completely.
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

        if ext == ".pdf":
            return self._parse_pdf(path, skip_pages)
        elif ext == ".md":
            return self._parse_md(path)
        elif ext == ".txt":
            return [Block(self._parse_txt(path))]
        elif ext == ".docx":
            return [Block(self._parse_docx(path))]
        elif ext == ".csv":
            return [Block(self._parse_csv(path))]

    def to_text(self, file_path: str) -> str:
        """All blocks of a file joined into one plain string."""
        return "\n\n".join(b.text for b in self.parse(file_path))

    # ── Individual parsers ──────────────────────────────────────

    def _parse_txt(self, path: Path) -> str:
        """Plain text — just read it directly."""
        return path.read_text(encoding="utf-8")

    def _parse_pdf(self, path: Path, skip_pages=()) -> List[Block]:
        """
        Extract text and tables from a PDF using PyMuPDF.
        Install: pip install pymupdf

        - Tables are found with PyMuPDF and turned into one line per row.
        - Bold or larger lines are treated as headings ("section").
        - Text under a "References" heading is skipped (until the next heading).
        - Lines repeated in the top/bottom margin of 3+ pages (running
          headers/footers) are skipped.
        - Pages in skip_pages are ignored (text, tables and headings).
        - Pages with almost no text (scanned / photo-only pages) are reported,
          because reading them needs OCR — out of scope here.
        """
        try:
            import pymupdf
        except ImportError:
            raise ImportError(
                "pymupdf is required for PDF parsing.\n"
                "Install it: pip install pymupdf"
            )

        doc = pymupdf.open(str(path))
        body_size = _body_font_size(doc)
        blocks: List[Block] = []
        headings = []            # stack of (level, heading text)
        paragraphs = []          # text of the current section
        pages = []               # pages the current section text came from
        image_only_pages = []
        last_was_heading = False
        repeated = _repeated_margin_lines(doc)

        def section():
            return " > ".join(h for _, h in headings)

        def flush():
            text = "\n".join(paragraphs).strip()
            if len(text.split()) >= 3:      # skip leftovers like a lone bullet or "Rice"
                blocks.append(Block(text, "text", {
                    "section": section(),
                    "page_start": pages[0],
                    "page_end": pages[-1],
                }))
            paragraphs.clear()
            pages.clear()

        for page_no, page in enumerate(doc, start=1):
            if page_no in skip_pages:
                continue
            if len(page.get_text().strip()) < 50:
                image_only_pages.append(page_no)

            tables = []             # (box, rows) of real tables, top to bottom
            for table in page.find_tables().tables:
                rows = _table_to_rows(table.extract())
                if rows:            # else: not a real table — keep its text below
                    tables.append((pymupdf.Rect(table.bbox), rows))
            tables.sort(key=lambda t: t[0].y0)
            table_boxes = [box for box, _ in tables]

            def add_tables_above(y):
                # A table gets the section of the heading printed above it
                while tables and tables[0][0].y0 <= y:
                    _, rows = tables.pop(0)
                    blocks.append(Block("\n".join(rows), "table", {
                        "section": section(),
                        "page_start": page_no,
                        "page_end": page_no,
                    }))

            page_blocks = page.get_text("dict")["blocks"]
            images = [pymupdf.Rect(b["bbox"]) + (-30, -30, 30, 30)
                      for b in page_blocks if b["type"] == 1]
            for b in page_blocks:
                add_tables_above(b["bbox"][1])
                # Text touching a photo is its caption, never a heading
                is_caption = any(pymupdf.Rect(b["bbox"]).intersects(img) for img in images)
                lines = []
                for line in b.get("lines", []):
                    if any(pymupdf.Rect(line["bbox"]).intersects(r) for r in table_boxes):
                        continue    # already captured as a table row
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if not text or text.isdigit():
                        continue    # skip blank lines and page numbers
                    if _in_margin(line, page) and _normalize(text) in repeated:
                        continue    # running page header/footer
                    if last_was_heading and _continues_heading(headings[-1][1], text):
                        # heading broken over two lines ("...pests and" / "nematodes")
                        headings[-1] = (headings[-1][0], _join_lines([headings[-1][1], text]))
                        continue
                    level = None if is_caption else _heading_level(line, text, body_size)
                    if level is None:
                        lines.append(text)
                        last_was_heading = False
                        continue
                    if (last_was_heading and headings[-1][0] == level and not _is_numbered(text)
                            and len((headings[-1][1] + " " + text).split()) <= 20):
                        # same heading continues on the next line
                        headings[-1] = (level, headings[-1][1] + " " + text)
                        continue
                    if lines and not _is_references(section()):
                        paragraphs.append(_join_lines(lines))   # text before the heading
                        pages.append(page_no)
                    lines = []
                    flush()
                    # "References" ends at the next heading, so it never becomes a parent
                    headings[:] = [h for h in headings if not _is_references(h[1])]
                    while headings and headings[-1][0] >= level:
                        headings.pop()
                    headings.append((level, text))
                    last_was_heading = True
                if lines and not _is_references(section()):
                    paragraphs.append(_join_lines(lines))
                    pages.append(page_no)
            add_tables_above(float("inf"))

        flush()

        if image_only_pages:
            print(f"[Parser] {path.name}: pages {image_only_pages} have almost no text "
                  f"(probably photos/scans) — their content is not indexed")

        if not blocks:
            raise ValueError(
                f"No text extracted from {path.name}.\n"
                "This may be a scanned PDF (image-based). "
                "Text-based PDFs work fine."
            )

        return blocks

    def _parse_md(self, path: Path) -> List[Block]:
        """
        Markdown: split by headings, keep tables row by row.

        A pipe table without a "|---|" line is not a real table — in our
        fact sheets these are photo captions, so they become
        "Photo captions: a; b".
        """
        text = path.read_text(encoding="utf-8")
        front = {}
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
        if match:
            import yaml
            front = yaml.safe_load(match.group(1)) or {}
            text = text[match.end():]

        extra = {k: str(front[k]) for k in ("title", "source_url") if front.get(k)}
        blocks: List[Block] = []
        headings = []            # stack of (level, heading text)
        lines = []

        def section():
            return " > ".join(h for _, h in headings)

        def flush():
            body = "\n".join(lines).strip()
            if body:
                blocks.append(Block(body, "text", {"section": section(), **extra}))
            lines.clear()

        all_lines = text.splitlines()
        i = 0
        while i < len(all_lines):
            line = all_lines[i].strip()
            heading = re.match(r"^(#{1,6})\s+(.*)$", line)
            if heading:
                flush()
                level = len(heading.group(1))
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, heading.group(2).strip(" *")))
            elif line.startswith("|"):
                table = []
                while i < len(all_lines) and all_lines[i].strip().startswith("|"):
                    table.append(all_lines[i].strip())
                    i += 1
                i -= 1
                cells = [[c.strip() for c in row.strip("|").split("|")] for row in table]
                if len(cells) > 1 and all(re.fullmatch(r":?-+:?", c) for c in cells[1] if c):
                    flush()
                    rows = _table_to_rows([cells[0]] + cells[2:])
                    if rows:
                        blocks.append(Block("\n".join(rows), "table", {"section": section(), **extra}))
                else:
                    captions = [c for row in cells for c in row if c]
                    lines.append("Photo captions: " + "; ".join(captions))
            elif line and not MD_FOOTER.match(line):
                lines.append(line)
            i += 1
        flush()
        return blocks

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


# ── Helpers ─────────────────────────────────────────────────────

def _clean_cell(cell):
    """Join words broken across lines ("formu-\nlations") and tidy spaces."""
    if cell is None:
        return None
    cell = re.sub(r"(\w)-\n(\w)", r"\1\2", cell)
    return re.sub(r"\s+", " ", cell).strip()


def _table_to_rows(cells) -> List[str]:
    """
    Turn a table (list of rows, first row = header) into lines like:
        "Fungicides: Copper hydroxide 77% WP; Dosage/ha a.i (g): 1000g"
    so every value stays next to its column name.

    Returns [] when the "table" is mostly empty (a false detection).
    """
    cells = [[_clean_cell(c) for c in row] for row in cells]
    if len(cells) < 2 or len(cells[0]) < 2:
        return []

    title = ""
    header = cells[0]
    if not _looks_like_header(header):
        header = None           # table continues from the previous page: all rows are data
    elif sum(1 for c in header if c and not re.fullmatch(r"\w{1,3}[.)]", c)) == 1:
        # First row is one title spanning the table (e.g. "A. Pesticides banned"),
        # not column names
        title = " ".join(c for c in header if c)
        cells = cells[1:]
        header = cells[0] if cells and _looks_like_header(cells[0]) else None
    if header is None:
        cells = [None] + cells  # keep the "first row = header" layout below
    else:
        spans = any(c is None for c in header)
        # A header cell spanning several columns comes as "Dosage/ha", None, None
        for i in range(1, len(header)):
            if header[i] is None:
                header[i] = header[i - 1]
        # Two-row header: the second row holds the sub-column names
        if (len(cells) > 2 and cells[1] and (spans or cells[1][0] is None)
                and _looks_like_header(cells[1])):
            header = [f"{h or ''} {s or ''}".strip() for h, s in zip(header, cells[1])]
            cells = [header] + cells[2:]

    data = [[c or "" for c in row] for row in cells[1:]]
    filled = sum(1 for row in data for c in row if c)
    if not data or filled < 0.4 * len(data) * len(data[0]):
        return []

    rows = []
    previous = None
    for row in data:
        if previous and any(row):
            # Empty leading cells belong to a merged cell from the row above
            for i, value in enumerate(row):
                if value:
                    break
                row[i] = previous[i]
        if header is None:
            parts = [v for v in row if v]
        else:
            parts = [f"{h or f'Column {i + 1}'}: {v}" for i, (h, v) in enumerate(zip(header, row)) if v]
        if parts:
            rows.append((f"{title}: " if title else "") + "; ".join(parts))
            previous = row
    return rows


def _looks_like_header(row) -> bool:
    """Column names are short labels, not numbers like "1." or "250"."""
    values = [c for c in row if c]
    return bool(values) and not any(
        re.fullmatch(r"[\d.,:%\s-]+", c) or len(c.split()) > 20 for c in values
    )


def _body_font_size(doc) -> float:
    """Most common font size in the document = normal body text size."""
    sizes = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"])] += len(span["text"])
    return sizes.most_common(1)[0][0] if sizes else 0


def _heading_level(line, text, body_size):
    """
    Returns a sortable level if the line looks like a heading, else None.
    Bigger font = higher level; "1.2." numbering = deeper than "1.".
    """
    spans = [s for s in line["spans"] if s["text"].strip()]
    if not spans or len(text.split()) > 15 or not re.search(r"[A-Za-z]", text):
        return None
    if not (text[0].isupper() or text[0].isdigit()):
        return None             # headings start with a capital letter or a number
    if text.lower() in ("contents", "table of contents", "index"):
        return None
    if re.search(r"\b(fig|figure|plate|photo)\.?\s*\d", text, re.I):
        return None             # figure captions stay as body text
    size = max(round(s["size"]) for s in spans)
    bold = all(s["flags"] & 16 or "bold" in s["font"].lower() or "black" in s["font"].lower()
               for s in spans)
    if not bold and size < body_size + 2:
        return None
    number = re.match(r"^(\d+(?:\.\d+)*)", text)
    depth = number.group(1).count(".") + 1 if number else 1
    return (-size, depth)


def _in_margin(line, page) -> bool:
    """Line sits in the top or bottom 10% of the page."""
    height = page.rect.height
    return line["bbox"][3] < 0.1 * height or line["bbox"][1] > 0.9 * height


def _normalize(text: str) -> str:
    return re.sub(r"\d+", "#", text)    # "Page 3" and "Page 4" count as the same line


def _repeated_margin_lines(doc) -> set:
    """Lines printed in the page margin on 3 or more pages = running headers/footers."""
    counts = Counter()
    for page in doc:
        seen = set()
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text and _in_margin(line, page):
                    seen.add(_normalize(text))
        counts.update(seen)
    return {text for text, n in counts.items() if n >= 3}


def _is_numbered(text: str) -> bool:
    """Starts like "1.", "1.2", "IV." or "a)" — i.e. a new numbered heading."""
    return bool(re.match(r"^(\d+(\.\d+)*\.?|[IVXivx]+\.|[A-Za-z]\))\s", text))


def _join_lines(lines: List[str]) -> str:
    """Join PDF lines into one paragraph, fixing words split with a hyphen."""
    text = lines[0]
    for line in lines[1:]:
        if text.endswith(("-", "\xad")) and line[:1].islower():
            text = text[:-1] + line
        else:
            text += " " + line
    return text.replace("\xad", "")    # soft hyphens are invisible break hints


def _continues_heading(heading: str, line: str) -> bool:
    """True when `line` is the rest of a heading cut at a hyphen or a joining word."""
    last_word = heading.split()[-1].lower() if heading.split() else ""
    return line[:1].islower() and (
        heading.endswith(("-", "\xad")) or last_word in {"and", "or", "of", "for", "in", "the", "to"}
    )


def _is_references(section: str) -> bool:
    last = section.split(" > ")[-1] if section else ""
    return bool(re.fullmatch(r"[\d.\s]*(references?|literature cited|bibliography)",
                             last.strip(), re.I))
