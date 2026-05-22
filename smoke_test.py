"""End-to-end smoke test.

Loads the sample documents through the real pipeline (loader → chunker →
embeddings → vector store → retriever → generator) and asks three questions:
a single-document fact, a cross-document fact, and an unanswerable one.

Run from the project root:
    python smoke_test.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from services.chunker import chunk_document
from services.document_loader import load_text
from services.embeddings import embed_texts
from services.generator import generate_answer
from services.retriever import retrieve
from services.vector_store import VectorStore

# Use a throw-away ChromaDB dir so we don't touch ./chroma_db
_TMP_DIR = tempfile.mkdtemp(prefix="kb_smoke_")

SAMPLE_DIR = Path(__file__).parent / "sample_documents"
QUESTIONS = [
    # Single-file answer, TXT source
    "What is the standard payment term in the supplier agreement?",
    # Single-file answer, sourced from a DOCX
    "Who has to approve an invoice of EUR 30,000?",
    # Single-file answer, sourced from the employee handbook TXT
    "How many days of annual leave do full-time employees get?",
    # Cross-document answer
    "How long must confidential information be protected?",
    # Should hit the fallback — not in any doc
    "What is the CEO's home address?",
]


def ingest(store: VectorStore) -> None:
    print(f"[*] Indexing samples from {SAMPLE_DIR}")
    # Skip any TXT files whose content was also bundled as PDF/DOCX, so we
    # really exercise the PDF and DOCX loaders without duplicating data.
    have_pdf = {p.stem for p in SAMPLE_DIR.glob("*.pdf")}
    have_docx = {p.stem for p in SAMPLE_DIR.glob("*.docx")}
    skip_txt = have_pdf | have_docx

    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".pdf", ".docx"}:
            continue
        if path.suffix.lower() in {".txt", ".md"} and path.stem in skip_txt:
            print(f"    - {path.name}: skipped (covered by PDF/DOCX)")
            continue
        text = load_text(path.name, path.read_bytes())
        chunks = chunk_document(path.name, text)
        print(f"    - {path.name}: {len(chunks)} chunks ({path.suffix})")
        if not chunks:
            continue
        vectors = embed_texts([c.text for c in chunks])
        store.add_chunks(chunks, vectors)
    print(f"[*] Total chunks: {store.count()}")


def main() -> int:
    store = VectorStore(persist_dir=_TMP_DIR)
    ingest(store)

    for q in QUESTIONS:
        print("\n" + "=" * 72)
        print(f"Q: {q}")
        chunks = retrieve(q, store)
        print(f"[retrieved {len(chunks)} chunk(s)]")
        for i, c in enumerate(chunks, 1):
            preview = c.text.replace("\n", " ")[:90]
            print(f"  {i}. {c.filename} chunk {c.chunk_index} "
                  f"(sim={c.similarity:.3f}): {preview}…")
        answer = generate_answer(q, chunks)
        print("\nA:", answer)

    shutil.rmtree(_TMP_DIR, ignore_errors=True)
    print("\n[*] Smoke test complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
