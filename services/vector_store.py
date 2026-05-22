"""Persistent ChromaDB-backed vector store for chunks + embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings

from .chunker import Chunk
from .config import CHROMA_DIR, COLLECTION_NAME


@dataclass
class RetrievedChunk:
    filename: str
    chunk_index: int
    text: str
    distance: float

    @property
    def similarity(self) -> float:
        """Cosine similarity in [0, 1]. Chroma returns distance = 1 - cosine."""
        sim = 1.0 - float(self.distance)
        return max(0.0, min(1.0, sim))


class VectorStore:
    def __init__(self, persist_dir: str = CHROMA_DIR):
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # --- writes ---------------------------------------------------------

    def remove_file(self, filename: str) -> None:
        """Delete all chunks belonging to a given filename."""
        self._collection.delete(where={"filename": filename})

    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")

        # Re-uploading the same file: clear previous version first.
        for filename in {c.filename for c in chunks}:
            self.remove_file(filename)

        self._collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"filename": c.filename, "chunk_index": c.chunk_index}
                for c in chunks
            ],
        )

    def clear(self) -> None:
        """Drop and recreate the collection."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # --- reads ----------------------------------------------------------

    def count(self) -> int:
        return self._collection.count()

    def list_documents(self) -> Dict[str, int]:
        """Return {filename: chunk_count} for everything stored."""
        if self.count() == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        counts: Dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            filename = meta.get("filename", "unknown")
            counts[filename] = counts.get(filename, 0) + 1
        return dict(sorted(counts.items()))

    def search(
        self,
        query_embedding: List[float],
        k: int,
        min_similarity: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        if self.count() == 0:
            return []
        k = min(k, self.count())
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        retrieved: List[RetrievedChunk] = []
        for text, meta, dist in zip(docs, metas, dists):
            chunk = RetrievedChunk(
                filename=meta.get("filename", "unknown"),
                chunk_index=int(meta.get("chunk_index", -1)),
                text=text,
                distance=float(dist),
            )
            if min_similarity is not None and chunk.similarity < min_similarity:
                continue
            retrieved.append(chunk)
        return retrieved
