# Example outputs

These are real outputs captured by running `python smoke_test.py` against the
bundled `sample_documents/` folder (TXT + PDF + DOCX). Exact wording will
vary between runs because Ollama is not byte-perfectly deterministic across
hardware, but the structure, citations, and grounding should match.

Indexing summary:

```
employee_handbook.txt:    6 chunks (.txt)
payment_policy.docx:      5 chunks (.docx)   — DOCX path exercised
supplier_agreement.pdf:   5 chunks (.pdf)    — PDF path exercised
Total chunks:            16
```

---

## Q1 — "What is the standard payment term in the supplier agreement?"

**Top retrieved chunks (cosine similarity)**

| Rank | Source | Sim |
|---|---|---|
| 1 | payment_policy.docx, chunk 0 | 0.711 |
| 2 | supplier_agreement.pdf, chunk 0 | 0.700 |
| 3 | payment_policy.docx, chunk 4 | 0.656 |
| 4 | supplier_agreement.pdf, chunk 2 | 0.648 |
| 5 | payment_policy.docx, chunk 3 | 0.645 |
| 6 | payment_policy.docx, chunk 2 | 0.643 |

**Answer**

> The standard payment term for suppliers with whom Acme has a signed master
> agreement follows the payment terms specified in that agreement, which
> override this policy.
>
> Sources:
> [Source 2: supplier_agreement.pdf, chunk 0]

**Note on this answer.** The contract chunk that actually says "thirty (30)
days from the invoice date" (`supplier_agreement.pdf, chunk 1`) did not rank
in the top-6 because the embedding for "standard payment term" lexically
favours the policy doc (which uses that exact phrase). The model answered
correctly *from what it was given* — see `MODEL_NOTES.md` § "Known
limitations" for the discussion of why a re-ranker would fix this.

---

## Q2 — "Who has to approve an invoice of EUR 30,000?"

**Answer**

> Invoices between EUR 5,000 and EUR 50,000 require additional approval from
> the Finance Manager.
>
> Sources:
> [Source 1: payment_policy.docx, chunk 1]

The substantive answer is correct (EUR 5K–50K → Finance Manager). The cited
Source 1 is `payment_policy.docx, chunk 1` (Invoice Submission); the
authoritative chunk for the EUR thresholds is actually chunk 2. The UI's
"Sources used" panel surfaces both chunks so the reviewer can verify
visually — see the discussion of source-attribution drift in `MODEL_NOTES.md`.

---

## Q3 — "How many days of annual leave do full-time employees get?"

**Answer**

> Full-time employees accrue 25 days of paid annual leave per calendar year.
>
> Sources:
> [Source 1: employee_handbook.txt, chunk 2]

Correct answer, correct citation (chunk 2 is the "Paid Time Off" section).

---

## Q4 — Cross-document: "How long must confidential information be protected?"

This question intentionally has two correct answers in two different
documents.

**Answer**

> According to SECTION 8 — CONFIDENTIALITY in the employee handbook and
> SECTION 6 — CONFIDENTIALITY in the supplier agreement, confidential
> information must be protected for a period of twenty-four (24) months
> after employment ends (employee handbook) or five (5) years after
> termination (supplier agreement).
>
> Sources:
> [Source 1: employee_handbook.txt, chunk 4]
> [Source 2: supplier_agreement.pdf, chunk 2]

Both answers surfaced, both citations correct. This is the case the
prototype handles best — a question whose answer is split across two
documents.

---

## Q5 — Not in the documents: "What is the CEO's home address?"

**Answer**

> I could not find enough information in the uploaded documents to answer
> this question.

No `Sources:` block — the model emitted the literal fallback sentence and
the post-processor stripped any trailing chatter. The UI relabels the
expander section from **"Sources used"** to **"Chunks considered"** in this
case, with a caption explaining that the chunks were retrieved but deemed
insufficient.

---

## How to reproduce

```bash
ollama serve &
ollama pull nomic-embed-text:v1.5
ollama pull llama3.2:3b
source .venv/bin/activate
python smoke_test.py
```
