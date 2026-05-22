"""Local Knowledge-Base Q&A — Streamlit UI.

Run with:
    streamlit run app.py

Requires a running Ollama server (`ollama serve`) with the models
configured in services/config.py already pulled.
"""
from __future__ import annotations

import time

import ollama
import streamlit as st

from services.chunker import chunk_document
from services.config import (
    EMBED_MODEL,
    FALLBACK_ANSWER,
    LLM_MODEL,
    MIN_SIMILARITY,
    OLLAMA_HOST,
    TOP_K,
)
from services.document_loader import UnsupportedFileType, load_text
from services.embeddings import embed_texts
from services.generator import generate_answer
from services.retriever import retrieve
from services.vector_store import VectorStore


# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Local Knowledge-Base Q&A",
    page_icon="📚",
    layout="wide",
)


# --------------------------------------------------------------------------
# Resource caches
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_store() -> VectorStore:
    return VectorStore()


@st.cache_data(ttl=5, show_spinner=False)
def ollama_status() -> dict:
    """Quick health check: is Ollama up, and are the needed models present?"""
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        models = {m["model"] for m in client.list().get("models", [])}
        # Ollama sometimes returns names with or without :latest
        normalized = {m.split(":")[0] for m in models} | models
        return {
            "ok": True,
            "embed_ready": EMBED_MODEL in normalized
            or f"{EMBED_MODEL}:latest" in models,
            "llm_ready": LLM_MODEL in models or LLM_MODEL.split(":")[0] in normalized,
            "models": sorted(models),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# --------------------------------------------------------------------------
# Sidebar — upload + KB management
# --------------------------------------------------------------------------

def render_sidebar(store: VectorStore) -> None:
    st.sidebar.title("📚 Knowledge Base")

    status = ollama_status()
    if not status.get("ok"):
        st.sidebar.error(
            "Ollama is not reachable at "
            f"{OLLAMA_HOST}.\n\nStart it with: `ollama serve`"
        )
    else:
        missing = []
        if not status["embed_ready"]:
            missing.append(f"`ollama pull {EMBED_MODEL}`")
        if not status["llm_ready"]:
            missing.append(f"`ollama pull {LLM_MODEL}`")
        if missing:
            st.sidebar.warning("Missing models:\n\n" + "\n\n".join(missing))
        else:
            st.sidebar.success("Ollama ready")

    st.sidebar.divider()
    st.sidebar.subheader("Upload documents")
    uploads = st.sidebar.file_uploader(
        "Drop .txt, .md, .pdf, or .docx files",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
        key="uploader",
    )
    if st.sidebar.button(
        "Index uploaded files",
        type="primary",
        disabled=not uploads,
        use_container_width=True,
    ):
        ingest_files(store, uploads)

    st.sidebar.divider()
    st.sidebar.subheader("Indexed files")
    docs = store.list_documents()
    if not docs:
        st.sidebar.caption("No documents indexed yet.")
    else:
        for name, n_chunks in docs.items():
            cols = st.sidebar.columns([4, 1])
            cols[0].markdown(f"**{name}**\n\n{n_chunks} chunks")
            if cols[1].button("✕", key=f"del::{name}", help=f"Remove {name}"):
                store.remove_file(name)
                st.rerun()

    if docs and st.sidebar.button(
        "Clear knowledge base", use_container_width=True
    ):
        store.clear()
        st.rerun()


def ingest_files(store: VectorStore, uploads) -> None:
    progress = st.sidebar.progress(0.0, text="Starting…")
    total = len(uploads)
    added_total = 0

    for i, upload in enumerate(uploads, start=1):
        progress.progress((i - 1) / total, text=f"Reading {upload.name}…")
        try:
            text = load_text(upload.name, upload.getvalue())
        except UnsupportedFileType as exc:
            st.sidebar.error(str(exc))
            continue
        except Exception as exc:
            st.sidebar.error(f"Failed to read {upload.name}: {exc}")
            continue

        chunks = chunk_document(upload.name, text)
        if not chunks:
            st.sidebar.warning(f"No extractable text in {upload.name}.")
            continue

        progress.progress(
            (i - 0.5) / total,
            text=f"Embedding {len(chunks)} chunks from {upload.name}…",
        )
        try:
            vectors = embed_texts([c.text for c in chunks])
        except Exception as exc:
            st.sidebar.error(f"Embedding failed for {upload.name}: {exc}")
            continue

        store.add_chunks(chunks, vectors)
        added_total += len(chunks)
        progress.progress(i / total, text=f"Indexed {upload.name}")

    progress.empty()
    if added_total:
        st.sidebar.success(
            f"Indexed {added_total} chunks across {total} file(s)."
        )
        st.rerun()


# --------------------------------------------------------------------------
# Main pane — question / answer / sources
# --------------------------------------------------------------------------

def render_main(store: VectorStore) -> None:
    st.title("Local Knowledge-Base Q&A")
    st.caption(
        f"Retrieval: top-{TOP_K} chunks (cosine ≥ {MIN_SIMILARITY:.2f}) · "
        f"Embeddings: `{EMBED_MODEL}` · LLM: `{LLM_MODEL}` · "
        "All inference runs locally via Ollama."
    )

    n_chunks = store.count()
    n_docs = len(store.list_documents())
    st.info(
        f"Knowledge base: **{n_docs}** document(s), **{n_chunks}** chunk(s)."
        if n_chunks
        else "Upload one or more documents from the sidebar to get started."
    )

    with st.form("ask_form", clear_on_submit=False):
        question = st.text_area(
            "Ask a question about the uploaded documents",
            placeholder="e.g. What is the payment deadline in the supplier agreement?",
            height=90,
        )
        submitted = st.form_submit_button(
            "Ask", type="primary", disabled=n_chunks == 0
        )

    if not submitted:
        return
    if not question.strip():
        st.warning("Please enter a question.")
        return

    with st.spinner("Retrieving relevant chunks…"):
        t0 = time.time()
        chunks = retrieve(question, store)
        t_retrieve = time.time() - t0

    if not chunks:
        st.error(FALLBACK_ANSWER)
        st.caption(
            f"No chunks passed the similarity threshold "
            f"(min cosine ≥ {MIN_SIMILARITY:.2f})."
        )
        return

    with st.spinner(f"Generating answer with {LLM_MODEL}…"):
        t0 = time.time()
        try:
            answer = generate_answer(question, chunks)
        except Exception as exc:
            st.error(f"LLM call failed: {exc}")
            return
        t_generate = time.time() - t0

    st.subheader("Answer")
    st.markdown(answer)
    st.caption(
        f"Retrieval: {t_retrieve*1000:.0f} ms · "
        f"Generation: {t_generate:.2f} s"
    )

    answered = answer.strip() != FALLBACK_ANSWER
    if answered:
        st.subheader("Sources used")
    else:
        st.subheader("Chunks considered")
        st.caption(
            "These chunks were retrieved but the model judged them "
            "insufficient to answer the question."
        )

    for i, c in enumerate(chunks, start=1):
        with st.expander(
            f"Source {i}: {c.filename}, chunk {c.chunk_index} "
            f"— similarity {c.similarity:.3f}",
            expanded=(i == 1),
        ):
            st.markdown(f"> {c.text}")


# --------------------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------------------

def main() -> None:
    store = get_store()
    render_sidebar(store)
    render_main(store)


main()
