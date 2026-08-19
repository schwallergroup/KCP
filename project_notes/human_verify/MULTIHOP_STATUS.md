# Multi-hop chemistry eval — build status (2026-08-19)

Branch: `multihop-chem-eval`. Everything below is **offline-built and validated**;
the live campaign is **prepared but NOT run** (budget gate:
[`LIVE_RUN_APPROVAL.md`](LIVE_RUN_APPROVAL.md), `tier_a_agent.md` §3).

## Suites (generated, witness- + fairness-validated)

| suite | tasks | notes |
|---|---|---|
| `evals/tasks/acidbase_multihop_2/` | 78 | 20 forced 2-hop conjugate chains × 4 modalities − 2 name-leak drops |
| `evals/tasks/acidbase_multihop_3/` | 22 | 6 forced 3-hop chains × 4 modalities − 2 name-leak drops |
| `evals/tasks/rxclass_multihop/` | 160 | 80 two-hop (tier4→tier2) + 80 three-hop (tier5/6→tier2/3); balanced bool-pos/bool-neg/choice |

Every row stores non-model-visible audit metadata: `hop_count`, ordered
`witness_iris`, `witness_ops`, `source_iri`/`answer_iri`, `family`, `modality`.
All pass `validate_task_suite(..., fair_questions=True)` against their cartridge
(exact-hop witness, no shortcut, unambiguous endpoint, no intermediate/gold leak).

Generators (deterministic): `scripts/build_acidbase_multihop_tasks.py`,
`scripts/build_rxclass_multihop_tasks.py`.
Review sheets: `acidbase_multihop_candidates_review.md`,
`rxclass_multihop_candidates_review.md` (mark keep/drop before running).

## Code changes

- `src/kcp/eval/tasks_tools.py` — exact-hop witness validation (pre-existing) +
  new endpoint-uniqueness check and `multihop_question_fairness_errors`
  (intermediate exposure / gold-answer leak, gated by `endpoint_in_prompt`).
- `src/kcp/reasoner.py` — `named_class_hierarchy_path` (fast HermiT-free path).
- `src/kcp/tools/reason.py` — new `hierarchy_path` op wired into the `reason` tool.
- `src/kcp/tool_descriptions.py` — SPARQL property-path example + hierarchy-path guidance.
- `src/kcp/eval/grade.py` — `RxClassGrader` dispatches `mh-rx-bool*`/`mh-rx-choice`.
- `src/kcp/eval/live.py` — per-item ordered `tool_trace` + `used_reason` /
  `used_graph_query` / `used_hierarchy_path` flags in `TaskRecord.extra`.
- Tests: `tests/test_tasks_multihop.py` (13 default + 1 slow), all green.

## Runner + grader (offline smoke passed with `--mock`)

- `scripts/run_multihop_eval.py` — cartridge_reason, temp 0, 8-step budget,
  reasoning on for gpt-oss/DeepSeek/Qwen, off for Mistral (**Apertus dropped**).
  Writes timestamped `results/multihop_reasoning_<UTC>/` (immutable task +
  run-manifest snapshots, resumable `raw/<group>/<model>.jsonl`, logs). Refuses
  to run live without `--execute`.
- `scripts/grade_multihop.py` — run-scoped identity grading; writes
  `grading/{per_item,accuracy,tool_use,audit}.csv` + `RESULTS.md`. Audit column
  `trace_touches_witness` separates demonstrated traversal from likely-parametric
  answers; no reasoning benefit is claimed from `cartridge_reason` availability alone.

## To execute (needs budget approval)

```bash
# 4 models × 260 tasks = 1040 agent runs
python scripts/run_multihop_eval.py                     # preflight + prepare + print cmd
python scripts/run_multihop_eval.py --execute --out results/multihop_reasoning_<UTC>
python scripts/grade_multihop.py --run results/multihop_reasoning_<UTC>
```
