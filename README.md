# Local Knowledge-Base Q&A

A small Streamlit web app that turns a folder of your own documents into a
searchable knowledge base, then answers questions about them using a **local**
LLM via [Ollama](https://ollama.com/). No API keys, no data leaving your
machine.

Every answer is grounded in the uploaded documents, returned with the exact
chunks that were used and a similarity score for each.

---

## Architecture at a glance

```
                ┌──────────────────────────────────────────────┐
   Upload  ──►  │ document_loader  →  chunker  →  embeddings   │  ──► ChromaDB
   (sidebar)    └──────────────────────────────────────────────┘      (./chroma_db)
                                                                            │
                                                                            ▼
   Question ──► retriever (cosine top-k) ──► generator (strict RAG) ──► Answer
                                                                       + Sources
```

- **Frontend & app:** Streamlit (one process)
- **Embeddings:** `nomic-embed-text:v1.5` via Ollama (768-dim, cosine)
- **Vector store:** ChromaDB, persisted to `./chroma_db/`
- **LLM:** `llama3.2:3b` via Ollama with a strict no-hallucination system prompt
- **Chunking:** `RecursiveCharacterTextSplitter` (800 chars / 150 overlap)

---

## 1. Install Ollama and pull the models

### macOS
```bash
brew install ollama
```
…or download the desktop app from <https://ollama.com/download>.

### Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Windows
Download the installer from <https://ollama.com/download/windows>.

### Start the Ollama server

Open a terminal and leave this running:
```bash
ollama serve
```
On macOS and Windows, launching the Ollama app (or running the Windows installer) starts the server automatically as a background process — you can skip `ollama serve` in that case.

### Pull the required models

In a second terminal:
```bash
ollama pull nomic-embed-text:v1.5
ollama pull llama3.2:3b
```

Sizes are about 270 MB and 2.0 GB respectively. If you have stronger hardware
you can substitute `mistral`, `llama3.1:8b`, etc. by changing `LLM_MODEL` in
`services/config.py`.

Verify everything is ready:
```bash
ollama list
```

---

## 2. Install Python dependencies

Python 3.10+ is required. A virtual environment is recommended.

**macOS / Linux:**
```bash
cd AIBEN_TASK
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
cd AIBEN_TASK
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If `py -3` is not available, try `python -m venv .venv`.

---

## 3. Run the web app

```bash
streamlit run app.py
```

The app opens automatically at <http://localhost:8501>.

---

## 4. How to use it

### Upload documents
1. Use the sidebar **"Upload documents"** widget to drop one or more files.
   Supported formats: `.txt`, `.md`, `.pdf`, `.docx`.
2. Click **"Index uploaded files"**. The app extracts text, splits it into
   ~800-character chunks with 150-character overlap, generates embeddings with
   `nomic-embed-text`, and stores them in `./chroma_db/`.
3. Indexed files appear in the sidebar with their chunk count. Re-uploading the
   same filename overwrites the previous version.

The included `sample_documents/` folder contains five test files covering all
three supported formats:

| File | Format | Source |
|---|---|---|
| `supplier_agreement.txt` | `.txt` | original |
| `supplier_agreement.pdf` | `.pdf` | regenerated from the TXT to exercise the PDF path |
| `payment_policy.txt` | `.txt` | original |
| `payment_policy.docx` | `.docx` | regenerated from the TXT to exercise the DOCX path |
| `employee_handbook.txt` | `.txt` | original |

Upload all of them and the app will index every format — or pick a subset.

### Ask questions
1. Type a question in the main pane and click **"Ask"**.
2. The app embeds your question, retrieves the top-6 most similar chunks
   (cosine similarity ≥ 0.25), and sends them to the local LLM with a strict
   RAG prompt.
3. The answer appears with inline citations such as
   `[Source 1: supplier_agreement.txt, chunk 4]`, followed by an expandable
   "Sources used" section that shows the full chunk text and the similarity
   score for each.

### How citations work

The LLM is instructed to:
1. Use **only** the provided context.
2. Cite sources at the end of its answer using the exact format
   `[Source N: filename, chunk_index]`.
3. If the context does not contain the answer, respond with the literal
   sentence:
   > I could not find enough information in the uploaded documents to answer
   > this question.

Independently of the LLM's text, the UI always shows the actual retrieved
chunks (file name, chunk index, similarity score, raw text) under
**Sources used**, so the reviewer can verify what the model was given.

### Clearing the knowledge base
- Remove a single file: click the **✕** next to its name in the sidebar.
- Wipe everything: click **"Clear knowledge base"**.

---

## 5. Try the sample documents

```bash
streamlit run app.py
# In the browser: upload everything in sample_documents/, click Index
# Then try:
#   - What is the standard payment term in the supplier agreement?
#   - How many days of annual leave do full-time employees get?
#   - What is the CEO's home address?   ← should refuse with the fallback line
```

See `example_outputs/example_questions.md` for the full list and
`example_outputs/example_outputs.md` for the expected shape of the answers.

---

## 6. Project layout

```
AIBEN_TASK/
├── app.py                      Streamlit UI entrypoint
├── smoke_test.py               End-to-end pipeline smoke test
├── requirements.txt
├── README.md                   ← this file
├── MODEL_NOTES.md              Model choices, limitations, tradeoffs
├── services/
│   ├── config.py               Model names, chunk size, top-k, paths
│   ├── document_loader.py      txt / md / pdf / docx → text
│   ├── chunker.py              RecursiveCharacterTextSplitter
│   ├── embeddings.py           Ollama embedding client
│   ├── vector_store.py         ChromaDB persistent wrapper
│   ├── retriever.py            query → top-k chunks
│   └── generator.py            strict-RAG prompt → LLM call
├── sample_documents/           5 sample files across 3 formats
├── example_outputs/
│   ├── example_questions.md
│   └── example_outputs.md
└── chroma_db/                  Created at runtime; persists the KB
```

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Sidebar says **"Ollama is not reachable"** | Run `ollama serve` in another terminal. |
| Sidebar says **"Missing models"** | `ollama pull nomic-embed-text:v1.5` and/or `ollama pull llama3.2:3b`. |
| Answers always say "could not find enough information" | Documents not indexed yet, or your question is too far from the content. Try one of the example questions first. |
| Generation is very slow | `llama3.2:3b` is the lightest model. On low-RAM machines, the first call after a restart loads the model into memory and can take 30+ seconds. Subsequent calls are much faster. |
| PDF imports as empty | The PDF is likely a scanned image; this prototype does not run OCR. Run an OCR pass first with `ocrmypdf` (pip-installable on macOS, Linux, and Windows), or export the source document as a text-based PDF before uploading. |

See `MODEL_NOTES.md` for design rationale and known limitations.
