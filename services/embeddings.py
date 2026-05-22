"""Embedding generation via local Ollama (nomic-embed-text)."""
from __future__ import annotations

from typing import List

import ollama

from .config import EMBED_MODEL, OLLAMA_HOST


_client = ollama.Client(host=OLLAMA_HOST)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts. Returns one vector per input string."""
    if not texts:
        return []
    response = _client.embed(model=EMBED_MODEL, input=texts)
    return list(response["embeddings"])


def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    vectors = embed_texts([query])
    return vectors[0]
