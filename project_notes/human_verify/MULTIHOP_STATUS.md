# Multi-hop chemistry eval — build status (2026-08-19)

On `master`. Offline-built and validated; the rxclass live run is executed into a
new `results/multihop_reasoning_<UTC>/` folder (no new branches, never pushed).

## Scope decisions
- **Acid-base multi-hop suites were DROPPED** (not chemically meaningful). Suites,
  generator, and review sheet removed. Only rxclass remains.
- **rxclass only** is run. Models: gpt-oss / DeepSeek / Qwen (reasoning on),
  Mistral (off). **Apertus excluded** (not configured in `backbone.py`).
- Prior `results/cartridge_acidbase` / `results/cartridge_rxclass` runs used
  `run_cartridge_baseline.py` with **reasoning="off"** (records are `{id,question,
  response}`, no reasoning metadata) — so this is the first reasoning=on run.

## Suite (witness- + fairness-validated)

| suite | tasks | notes |
|---|---|---|
| `evals/tasks/rxclass_multihop/` | 160 | 80 two-hop (tier4→tier2) + 80 three-hop (tier5/6→tier2/3); balanced bool-pos/bool-neg/choice, confusable same-tier foils |

Rows carry non-model-visible audit metadata: `hop_count`, ordered `witness_iris`,
`witness_ops`, `source_iri`/`answer_iri`, `family`, `modality`. All pass
`validate_task_suite(fair_questions=True)`. Generator:
`scripts/build_rxclass_multihop_tasks.py`. Review sheet:
`rxclass_multihop_candidates_review.md`.

## Code (on master)
- `tasks_tools`: exact-hop witness validation + endpoint-uniqueness +
  `multihop_question_fairness_errors`.
- `reasoner.named_class_hierarchy_path` → wired as the `reason` tool's
  `hierarchy_path` op; guidance in `tool_descriptions`.
- `grade.RxClassGrader` dispatches `mh-rx-bool*`/`mh-rx-choice`.
- `live.run_agent_task` records ordered `tool_trace` + `used_reason` /
  `used_graph_query` / `used_hierarchy_path`.
- Tests: `tests/test_tasks_multihop.py` (9 default + 1 slow).

## Run + grade
```bash
# 160 tasks × 4 models = 640 runs, cartridge_reason, temp 0, 8 steps, resumable
python scripts/run_multihop_eval.py --execute --out results/multihop_reasoning_<UTC>
python scripts/grade_multihop.py --run results/multihop_reasoning_<UTC>
```
Runner refuses to run live without `--execute`. Grader is run-scoped and reports a
`trace_touches_witness` audit (real traversal vs. likely parametric recall); no
reasoning benefit is claimed from `cartridge_reason` availability alone.
