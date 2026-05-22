"""Glue between query embedding and the vector store."""
from __future__ import annotations

from typing import List

from .config import MIN_SIMILARITY, TOP_K
from .embeddings import embed_query
from .vector_store import RetrievedChunk, VectorStore


def retrieve(
    query: str,
    store: VectorStore,
    k: int = TOP_K,
    min_similarity: float = MIN_SIMILARITY,
) -> List[RetrievedChunk]:
    """Embed the query and return the top-k chunks above the similarity floor."""
    query = (query or "").strip()
    if not query:
        return []
    vector = embed_query(query)
    return store.search(vector, k=k, min_similarity=min_similarity)
