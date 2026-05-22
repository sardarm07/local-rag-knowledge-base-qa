"""Load text from uploaded files (txt, pdf, docx)."""
from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from docx import Document


class UnsupportedFileType(Exception):
    pass


# Collapse runs of spaces/tabs (common in PDF text extraction) but preserve
# paragraph breaks. Helps embedding quality on PDFs produced by tools that
# pad each line to a fixed column width.
_WS_RUN = re.compile(r"[ \t]+")
_LEADING_WS = re.compile(r"^[ \t]+", re.MULTILINE)
_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_MULTI_BLANK = re.compile(r"\n{3,}")


def _normalize(text: str) -> str:
    text = _WS_RUN.sub(" ", text)
    text = _LEADING_WS.sub("", text)
    text = _TRAILING_WS.sub("", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def load_text(filename: str, file_bytes: bytes) -> str:
    """Return the plain-text contents of an uploaded file.

    Supported extensions: .txt, .md, .pdf, .docx
    """
    ext = Path(filename).suffix.lower()

    if ext in {".txt", ".md"}:
        raw = file_bytes.decode("utf-8", errors="replace")
    elif ext == ".pdf":
        raw = _load_pdf(file_bytes)
    elif ext == ".docx":
        raw = _load_docx(file_bytes)
    else:
        raise UnsupportedFileType(
            f"Unsupported file type: {ext}. Use .txt, .md, .pdf, or .docx."
        )

    return _normalize(raw)


_PDF_HYPHEN_LINEBREAK = re.compile(r"-\n(\w)")
_PDF_MIDWORD_LINEBREAK = re.compile(r"(\w)\n(\w)")


def _fix_pdf_linebreaks(text: str) -> str:
    """Rejoin words split across lines by fixed-column PDF rendering.

    Conservative: only rejoins (a) hyphenated words like `extrac-\ntion` and
    (b) mid-word line breaks where both sides are word characters. Sentence
    breaks (`.\n`, `:\n`) and paragraph breaks (`\n\n`) are preserved.
    """
    text = _PDF_HYPHEN_LINEBREAK.sub(r"\1", text)
    text = _PDF_MIDWORD_LINEBREAK.sub(r"\1\2", text)
    return text


def _load_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append(_fix_pdf_linebreaks(text))
    return "\n\n".join(pages)


def _load_docx(file_bytes: bytes) -> str:
    doc = Document(BytesIO(file_bytes))
    parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    # also include text from tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text and cell.text.strip():
                    parts.append(cell.text.strip())
    return "\n".join(parts)
