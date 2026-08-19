# rxclass-core build recipe

Standalone ReactionClassifier template/mechanism taxonomy cartridge.
**Not** merged with `rxno-core` (named-reaction ontology). Domain: `rxclass`.

## Source

- Local checkout: `data/ReactionClassifier/` (MIT License, Daniel Armstrong / [schwallergroup](https://github.com/schwallergroup/ReactionClassifier))
- Taxonomy: `data/ReactionClassifier/src/reactionclassifier/data/taxonomy.json` (~14,060 dotted codes)
- Exact templates: `class_to_templates.json` (shortest 1–3 SMIRKS per class)
- Generalised SMIRKS: `granularity_examples.json` and `granularity_examples_medchem.json`

`Other` and `CONFLICT*` labels are dropped. Hierarchy is the dotted-code prefix.

## Build

```bash
kcp-builder from-rxclass \
  --taxonomy data/ReactionClassifier/src/reactionclassifier/data/taxonomy.json \
  --templates data/ReactionClassifier/src/reactionclassifier/data/class_to_templates.json \
  --granularity data/ReactionClassifier/src/reactionclassifier/data/granularity_examples.json \
  --granularity data/ReactionClassifier/src/reactionclassifier/data/granularity_examples_medchem.json \
  --out cartridges/rxclass-core \
  --id rxclass-core \
  --skip-consistency
```

HermiT is **not** run on the full ~14k-class tree (slow). The asserted hierarchy is prefix-closed and acyclic by construction. Pass `--check-consistency` only on fixture slices.

Large ontology blobs under `cartridges/rxclass-core/ontology/` and `index/` are gitignored; keep `manifest.json`, `summary.md`, `RECIPE.md`, and CQs in git.

## Verify

```bash
kcp-eval cq --cartridge rxclass-core
kcp-eval validate-tasks --domain rxclass --cartridge rxclass-core --fair-questions
```

Gold suite: `evals/tasks/rxclass/tasks.jsonl` (80, promoted 2026-08-14). Factorial is **opt-in only**:

```bash
--domain rxclass:rxclass-core
```

Do **not** add `rxclass:rxclass-core` to `default_factorial_domains()`.
