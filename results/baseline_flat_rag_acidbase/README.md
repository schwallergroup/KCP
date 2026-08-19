Stuffed-abox / full-context RAG baseline for acid/base QA (no grading).

Not the repo `flat_rag` tool mode (`flat_search`). The full
`cartridges/chebi-acidbase/ontology/abox.ttl` is pasted into every prompt.

Each `*.jsonl` line is exactly:

```json
{"id": "acidbase_ii:ab_d02867", "question": "...", "response": "..."}
```

Same 200 questions and 5 models as `results/baseline_closed_book/`.
