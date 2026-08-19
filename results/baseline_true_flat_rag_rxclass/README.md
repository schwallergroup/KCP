True flat RAG baseline for rxclass QA (no grading).

BM25 over the full `rxclass-core` ABox plus TBox labels (not the stuffed
`abox_excerpt.ttl` oracle). Each prompt receives the top-5 retrieved
documents.

Each `*.jsonl` line is:

```json
{"id": "rxclass:rxc_f1_000", "question": "...", "response": "...", "retrieved_iris": ["..."]}
```

Same 80 questions and 5 models as `results/baseline_closed_book_rxclass/`.
