Stuffed-context / full-context RAG baseline for rxclass QA (no grading).

Not the repo `flat_rag` tool mode (`flat_search`). Same protocol as
`results/baseline_closed_book_rxclass/` plus ontology facts in the prompt.

The full `cartridges/rxclass-core/ontology/abox.ttl` is ~5.5 MB and does not
fit. `abox_excerpt.ttl` is the oracle subgraph for the 80 candidates:

- all `source_iri` nodes (43)
- `rdfs:subClassOf` ancestors
- parent-siblings (f4 foil classes)
- abox facts (`code`, `hasFunctionalGroup`, `hasMechanism`; `smirks` only on
  the 43 source nodes)
- tbox `rdfs:label` / `rdfs:subClassOf` (rxclass stores labels in tbox, not abox)

Each `*.jsonl` line is exactly:

```json
{"id": "rxclass:rxc_f1_000", "question": "...", "response": "..."}
```

Same 80 questions and 5 models as `results/baseline_closed_book_rxclass/`.
