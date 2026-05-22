# Model choices, design notes, and limitations

## Embedding model — `nomic-embed-text:v1.5`

- 768-dim, ~137M parameters, ~270 MB on disk via Ollama.
- Pinned to the explicit `:v1.5` tag requested in the brief (Ollama's
  `:latest` tag points at the same blob, but pinning makes the setup
  reproducible).
- Strong general-purpose retrieval quality for English; supports a long input
  window (8192 tokens) so a 50–60 page document chunks comfortably without
  pre-truncation.
- Stored in ChromaDB with `hnsw:space=cosine`; the UI converts Chroma's
  cosine *distance* to a *similarity* in `[0, 1]` via `1 - distance`.

Alternatives I considered:
- `mxbai-embed-large` — slightly higher MTEB scores but ~700 MB and slower; not
  worth it on a laptop for a prototype.
- OpenAI / Cohere embeddings — disqualified by the "local only" requirement.

## Generation model — `llama3.2:3b`

- ~2.0 GB, runs comfortably on an 8–16 GB Mac, with usable latency
  (~2–5 s per answer on M-series after warmup).
- Suggested by the task brief and the best fit for "works on typical hardware".
- Used with `temperature=0.1` and `num_ctx=4096` to favour faithfulness over
  creativity.

Reviewers with stronger machines can swap in `mistral` or `llama3.1:8b` by
editing `LLM_MODEL` in `services/config.py` — no other code changes needed.
`llama3.1:70b` is deliberately not the default per the brief.

## Anti-hallucination strategy

Three layers, defence in depth:

1. **Retrieval floor.** Chunks below cosine similarity `0.25` are dropped
   *before* the LLM ever sees them. If nothing passes the floor, the app
   returns the fallback sentence without calling the LLM at all.
2. **Strict system prompt.** The LLM is told (a) use only the provided
   context, (b) if the context is insufficient, return the literal fallback
   sentence, (c) cite every source in the exact `[Source N: filename,
   chunk N]` format. See `services/generator.py`.
3. **Independent UI display.** The "Sources used" panel always shows the
   actual retrieved chunks with similarity scores, independent of what the
   LLM wrote. The reviewer can verify what the model had access to.

The cited fallback sentence is centralised in `services/config.FALLBACK_ANSWER`
so the prompt and the UI cannot drift apart.

## Chunking — 800 chars, 150 overlap

`RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]`.

- 800 chars (~150–200 tokens) gives each chunk enough self-contained context
  for the LLM but keeps the top-4 retrieval well within the 4 K context window.
- 150-char overlap reduces the chance of an answer being split across a chunk
  boundary.
- For documents with long, structured sections (contracts, policies), this
  empirically beats both fixed-size and naïve sentence splitting.

## Persistence

ChromaDB with `PersistentClient(path="./chroma_db")` so uploads survive an app
restart. Re-uploading a file with the same name deletes the prior chunks
first, so versions don't accumulate. A "Clear knowledge base" button wipes
the collection entirely.

## Known limitations observed in testing

These are real failure modes I hit while smoke-testing with `llama3.2:3b`. I
chose to document them honestly rather than tune them away with brittle
workarounds.

### Retrieval can miss the most specific chunk when the question paraphrases
The query "What is the standard payment term in the supplier agreement?"
ranks `payment_policy.docx` chunks above `supplier_agreement.pdf, chunk 1`
because the policy doc literally contains the phrase "standard payment
term", while the contract phrases it as "PAYMENT TERMS … thirty (30) days
from the invoice date". Pure dense retrieval has no lexical boost.

**Real fix:** add a cross-encoder reranker (e.g. `bge-reranker-base`) over
the top-N retrieved chunks, or a hybrid BM25 + dense scorer. Out of scope
for this prototype.

### Source-attribution drift on small models
At 3B parameters, the LLM sometimes cites `[Source 1: …]` when the content
it actually used came from `[Source 2: …]`. The `normalize_citations()`
post-processor in `services/generator.py` guarantees the bracketed citation
points to the *correct file + chunk for whatever Source number the model
named*, so a `[Source 2: …]` label always resolves to the second chunk in
the retrieved list. But the model may still name the wrong source number.

The UI mitigates this with **transparency over correctness**: the "Sources
used" panel always shows all retrieved chunks with full text and similarity
scores, so a reviewer can spot-check whether the cited chunk actually
supports the claim.

**Real fix:** upgrade to `llama3.1:8b` or `mistral` (one-line config
change). Stronger reasoning models track source labels far more reliably.

### PDF text from fixed-column rendering pipelines
PDFs produced by tools that wrap text at a fixed column width (e.g.
`cupsfilter`) end up with line breaks mid-word ("Lt\nd.", "Agr\neement").
The loader applies a conservative rejoin (`_fix_pdf_linebreaks` in
`services/document_loader.py`) for hyphenated and mid-word breaks, which
recovers most cases. Real PDFs from Word/LaTeX/Pages don't have this
problem.

## What this prototype does **not** do

- **No OCR.** Scanned PDFs come through as empty text. The UI surfaces this
  with a warning ("No extractable text in …"). For real use, pre-process with
  `pdftotext`, `ocrmypdf`, or similar.
- **No multi-turn conversation memory.** Each question is independent; the LLM
  does not see previous Q&A pairs. This is intentional — it keeps the
  grounding strict and the prompt small.
- **No reranking.** Retrieved chunks go straight to the LLM in cosine-similarity
  order. A cross-encoder reranker (e.g. `bge-reranker-base`) would noticeably
  improve precision but adds another model dependency.
- **No streaming.** Answers are returned as a single block. Streaming would be
  a small Streamlit/Ollama tweak if desired.
- **No auth / multi-user.** Single local user, single shared KB.
- **English-tuned.** Both the embedder and the LLM handle other languages, but
  prompt and threshold are tuned on English.

## What I'd add next

1. **Reranking** with a small cross-encoder before sending to the LLM.
2. **Streaming responses** for snappier perceived latency.
3. **Per-document namespaces** so the user can scope a question to one file.
4. **Token-aware chunking** (`tiktoken` or a local tokenizer) instead of
   character-count chunking.
5. **A "show raw prompt" debug toggle** so reviewers can inspect exactly what
   the LLM received.

## Files where the design decisions live

| Decision | Location |
|---|---|
| Model names, chunk size, top-k, similarity floor, fallback sentence | `services/config.py` |
| Strict-RAG system prompt | `services/generator.py` |
| Cosine-distance → similarity conversion | `services/vector_store.RetrievedChunk.similarity` |
| Chunking strategy | `services/chunker.py` |
