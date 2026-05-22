"""Split documents into overlapping chunks suitable for embedding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class Chunk:
    filename: str
    chunk_index: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.filename}::chunk_{self.chunk_index}"


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)


def chunk_document(filename: str, text: str) -> List[Chunk]:
    """Split a document's text into ordered, overlapping chunks."""
    if not text or not text.strip():
        return []
    pieces = _splitter.split_text(text)
    return [
        Chunk(filename=filename, chunk_index=i, text=piece.strip())
        for i, piece in enumerate(pieces)
        if piece.strip()
    ]
