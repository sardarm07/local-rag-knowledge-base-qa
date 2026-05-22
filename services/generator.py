"""Strict-RAG answer generation using a local Ollama LLM."""
from __future__ import annotations

import re
from typing import List

import ollama

from .config import FALLBACK_ANSWER, LLM_MODEL, OLLAMA_HOST
from .vector_store import RetrievedChunk


_client = ollama.Client(host=OLLAMA_HOST)

# Bracketed form: [Source 1], [Source 2: filename, chunk K], [SOURCE 3 — foo]
_BRACKETED_CITATION_RE = re.compile(
    r"\[\s*Source\s+(\d+)[^\]]*\]", re.IGNORECASE
)
# Non-bracketed form the small model sometimes writes inline:
#   "Source 1: payment_policy.docx, chunk 3"
# Captures the source number; the filename/chunk it wrote are discarded.
# Lookbehind skips matches already inside a bracketed citation.
_INLINE_CITATION_RE = re.compile(
    r"(?<!\[)Source\s+(\d+)\s*[:\(]\s*[\w.\- /]+?,\s*chunk\s+\d+\s*\)?",
    re.IGNORECASE,
)


def normalize_citations(answer: str, chunks: List[RetrievedChunk]) -> str:
    """Rewrite every Source-N reference to the authoritative `[Source N: filename, chunk K]`.

    Small local LLMs sometimes (a) confuse the source-number label with the
    chunk-index field and (b) write inline citations without brackets. We have
    the ground truth in `chunks`, so we override whatever the model wrote.
    """
    def replace(match: re.Match) -> str:
        n = int(match.group(1))
        if 1 <= n <= len(chunks):
            c = chunks[n - 1]
            return f"[Source {n}: {c.filename}, chunk {c.chunk_index}]"
        return match.group(0)

    # Inline (un-bracketed) first, then bracketed. Order matters — we want the
    # inline rewrite to produce bracketed output that won't get re-matched.
    answer = _INLINE_CITATION_RE.sub(replace, answer)
    answer = _BRACKETED_CITATION_RE.sub(replace, answer)
    return answer


SYSTEM_PROMPT = f"""You are a strict knowledge-base assistant.

Rules you MUST follow:
1. Answer ONLY using facts found in the CONTEXT below. Do not use any prior or general knowledge.
2. If the CONTEXT does not contain enough information to answer the question, respond with EXACTLY this sentence and nothing else:
   "{FALLBACK_ANSWER}"
3. Keep the answer short, factual, and directly tied to the CONTEXT. Do not speculate, do not paraphrase loosely, do not add commentary.
4. After the answer, on a new line write "Sources:" followed by one citation per line in this EXACT format:
   [Source N: <filename>, chunk <chunk_index>]
   Cite ONLY the sources whose quoted text you actually used to construct your answer. If a specific fact came from Source 3, cite Source 3 — not Source 1 or 2.
5. Never invent filenames, chunk numbers, or facts. Use the exact (filename, chunk) labels shown in the CONTEXT.
"""


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        header = f"[Source {i}: {c.filename}, chunk {c.chunk_index}]"
        blocks.append(f"{header}\n\"{c.text}\"")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, chunks: List[RetrievedChunk]) -> str:
    context = _format_context(chunks) if chunks else "(no context retrieved)"
    return (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "Write your answer now, following all the rules."
    )


def generate_answer(query: str, chunks: List[RetrievedChunk]) -> str:
    """Call the local LLM with a strict RAG prompt and return its raw text."""
    if not chunks:
        return FALLBACK_ANSWER

    user_prompt = build_user_prompt(query, chunks)
    response = _client.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": 0.1,
            "num_ctx": 4096,
        },
    )
    raw = response["message"]["content"].strip()
    # If the model emitted the fallback line, drop anything it appended after.
    if FALLBACK_ANSWER in raw:
        return FALLBACK_ANSWER
    return normalize_citations(raw, chunks)
