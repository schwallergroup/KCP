Closed-book baseline (no grading).

Each `*.jsonl` line is exactly:

```json
{"id": "acidbase_ii:ab_d02867", "question": "...", "response": "..."}
```

- `id` = `<suite>:<task_id>` pointing at `evals/tasks/<suite>/tasks.jsonl`
- Suites: acidbase_ii, acidbase_ss, acidbase_is, acidbase_si (50 simple conjugate questions each)
- Models: oss, deepseek, apertus, mistral, qwen
- Closed book, temperature 0, reasoning off, no tools, no scores
