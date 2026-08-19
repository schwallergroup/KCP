Closed-book baseline for `evals/tasks/rxclass/candidates.jsonl` (no grading).

Each `*.jsonl` line is exactly:

```json
{"id": "rxclass:rxc_f1_000", "question": "...", "response": "..."}
```

- `id` = `rxclass:<candidate id>`
- 80 questions × 5 models
- Closed book, temperature 0, reasoning off, no tools, no scores
