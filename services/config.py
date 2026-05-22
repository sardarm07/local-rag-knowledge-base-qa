"""Central configuration for the local knowledge-base app."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ollama
OLLAMA_HOST = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:v1.5"
LLM_MODEL = "llama3.2:3b"

# Chunking
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval
TOP_K = 6
MIN_SIMILARITY = 0.25  # filter out clearly irrelevant chunks

# Storage
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")
COLLECTION_NAME = "knowledge_base"

# The exact sentence the LLM must return when context is insufficient.
FALLBACK_ANSWER = (
    "I could not find enough information in the uploaded documents "
    "to answer this question."
)
