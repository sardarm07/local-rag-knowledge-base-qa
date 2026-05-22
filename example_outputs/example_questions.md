# Example questions

These exercise the system against the bundled sample documents in
`sample_documents/`. The smoke test (`smoke_test.py`) runs questions #1–4
and #9 automatically; the rest are good for manual exploration in the UI.

## Single-document answers (clean, easy)

1. **What is the standard payment term in the supplier agreement?**
   _Targets:_ `supplier_agreement.pdf` § 3. _Caveat:_ paraphrasing favours
   the policy doc — see Q1 in `example_outputs.md` and the "Known
   limitations" section of `MODEL_NOTES.md`. Asking _"What does the supplier
   agreement say about when invoices must be paid?"_ retrieves the
   "30 days" chunk much more reliably.
2. **When does the supplier warranty expire?**
   _Targets:_ `supplier_agreement.pdf` § 5 (24 months from delivery).
3. **Who has to approve an invoice of EUR 30,000?**
   _Targets:_ `payment_policy.docx` § 4 (Finance Manager).
4. **When are payment runs executed?**
   _Targets:_ `payment_policy.docx` § 5 (Tuesdays and Fridays).
5. **How many days of annual leave do full-time employees get?**
   _Targets:_ `employee_handbook.txt` § 3 (25 days).
6. **How long is the parental leave for a non-birthing parent?**
   _Targets:_ `employee_handbook.txt` § 5 (8 weeks).

## Cross-document answers (model needs to synthesize)

7. **What happens if Acme pays a supplier invoice late?**
   _Targets:_ `supplier_agreement.pdf` § 3 + `payment_policy.docx` § 6 —
   both reference statutory interest under applicable law / EU directive.
8. **How long must confidential information be protected?**
   _Targets:_ `supplier_agreement.pdf` § 6 (5 years post-termination) and
   `employee_handbook.txt` § 8 (24 months post-employment). The
   `llama3.2:3b` model handles this one well — see Q4 in
   `example_outputs.md`.

## "I don't know" tests — must return the exact fallback

9. **What is the CEO's home address?**
10. **What is the company's revenue for Q3 2024?**
11. **Who is the head of cybersecurity at Acme?**

For each of these, the app must respond with EXACTLY:

> I could not find enough information in the uploaded documents to answer
> this question.

The UI also relabels the chunks panel from **"Sources used"** to
**"Chunks considered"** to make it clear that nothing in the documents was
actually used to construct an answer.
