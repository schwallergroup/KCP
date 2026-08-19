True flat RAG baseline for acid/base QA (no grading).

BM25 over one flattened document per ABox entity (label, IUPAC synonym,
SMILES, conjugate-acid/base partner labels). Each prompt receives the
top-5 retrieved documents, not the whole ABox.

Each `*.jsonl` line is:

```json
{"id": "acidbase_ii:ab_d02867", "question": "...", "response": "...", "retrieved_iris": ["..."]}
```

Same 200 questions and 5 models as `results/baseline_closed_book/`.
