#!/usr/bin/env python3
"""Run-scoped grading + trace audit for a multihop_reasoning_<UTC> run.

Reads results/<run>/raw/<group>/<model>.jsonl (TaskRecord dumps written by
run_multihop_eval.py), regrades each answer by chemical / hierarchy identity
using the same graders as the one-hop suites, and writes conservative,
hop-aware tables into results/<run>/grading/ WITHOUT touching any existing
one-hop result table.

Outputs (all under <run>/grading/):
  per_item.csv     one row per (group, model, task) with verdict + failure mode
  accuracy.csv     lenient/strict by domain x hop x modality x family x model
                   x reasoning x tool-strategy
  tool_use.csv     reason/graph_query/hierarchy_path rates + failure counts
  audit.csv        per correct item: did the trace touch the witness path?
  RESULTS.md       headline table + conservative interpretation notes

Grading is identity-based (AcidBaseGrader / RxClassGrader). A "reasoning benefit"
is NOT claimed from cartridge_reason availability alone: audit.csv separates
answers whose trace actually queried the witness path from likely-parametric
answers with no grounding tool call.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kcp.eval.grade import AcidBaseGrader, RxClassGrader, Verdict  # noqa: E402
from kcp.eval.resolve import NameResolver  # noqa: E402

DEFAULT_EQUIV = ROOT / "evals" / "tasks" / "acidbase" / "name_equivalences.json"
RXCLASS_ABOX = ROOT / "cartridges" / "rxclass-core" / "ontology" / "abox.ttl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def tool_strategy(extra: dict[str, Any]) -> str:
    if extra.get("used_hierarchy_path"):
        return "hierarchy_path"
    if extra.get("used_reason"):
        return "reason_other"
    if extra.get("used_graph_query"):
        return "graph_query"
    return "no_grounding_tool"


def query_failed(extra: dict[str, Any]) -> bool:
    for step in extra.get("tool_trace") or []:
        if step.get("tool") in {"graph_query", "semantic_search"} and not step.get("ok"):
            return True
    return False


def trace_touches_witness(extra: dict[str, Any], task: dict[str, Any]) -> bool:
    """Did any tool call reference a witness IRI (source/intermediate/endpoint)?"""
    witness = {str(i) for i in task.get("witness_iris") or []}
    if not witness:
        return False
    for step in extra.get("tool_trace") or []:
        blob = json.dumps(step.get("args") or {})
        if any(iri in blob for iri in witness):
            return True
    return False


def classify(rec: dict[str, Any], verdict: Verdict) -> str:
    err = rec.get("error")
    if err == "max_steps_exceeded":
        return "max_steps"
    if err and str(err).startswith("agent_error"):
        return "runtime_error"
    if verdict.abstained:
        return "abstained"
    if verdict.unresolved:
        return "unresolved"
    return "graded"


def grade_run(run: Path, equivalences: Path) -> tuple[list[dict], dict]:
    acidbase = AcidBaseGrader(NameResolver.from_json(equivalences))
    rxclass = RxClassGrader.from_cartridge(str(RXCLASS_ABOX))

    raw = run / "raw"
    per_item: list[dict] = []
    for group_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        group = group_dir.name
        domain = "acidbase" if group.startswith("acidbase") else "rxclass"
        tasks = {
            str(t["id"]): t
            for t in read_jsonl(run / "tasks" / f"{group}.jsonl")
        }
        for model_file in sorted(group_dir.glob("*.jsonl")):
            model = model_file.stem
            for rec in read_jsonl(model_file):
                task = tasks.get(str(rec.get("task_id")))
                if task is None:
                    continue
                extra = rec.get("extra") or {}
                answer = str(extra.get("answer") or "")
                grader = acidbase if domain == "acidbase" else rxclass
                verdict = grader.grade(answer, task)
                per_item.append(
                    {
                        "group": group,
                        "domain": domain,
                        "hop": task.get("hop_count"),
                        "modality": task.get("modality", ""),
                        "family": task.get("family", ""),
                        "model": model,
                        "reasoning": extra.get("reasoning", "off"),
                        "task_id": rec.get("task_id"),
                        "lenient": int(verdict.lenient),
                        "strict": int(verdict.strict),
                        "outcome": classify(rec, verdict),
                        "abstained": int(verdict.abstained),
                        "tool_strategy": tool_strategy(extra),
                        "used_reason": int(bool(extra.get("used_reason"))),
                        "used_graph_query": int(bool(extra.get("used_graph_query"))),
                        "used_hierarchy_path": int(bool(extra.get("used_hierarchy_path"))),
                        "query_failed": int(query_failed(extra)),
                        "trace_touches_witness": int(trace_touches_witness(extra, task)),
                        "tokens_in": rec.get("tokens_in", 0),
                        "tokens_out": rec.get("tokens_out", 0),
                        "latency_s": round(float(extra.get("latency_s") or 0.0), 2),
                        "answer": answer[:200],
                    }
                )
    return per_item, {}


def _rate(rows: list[dict], key: str) -> float:
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0


def aggregate(per_item: list[dict], dims: list[str]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in per_item:
        buckets[tuple(r[d] for d in dims)].append(r)
    out = []
    for key, rows in sorted(buckets.items(), key=lambda kv: [str(x) for x in kv[0]]):
        row = dict(zip(dims, key))
        row["n"] = len(rows)
        row["lenient"] = _rate(rows, "lenient")
        row["strict"] = _rate(rows, "strict")
        row["reason_rate"] = _rate(rows, "used_reason")
        row["gq_rate"] = _rate(rows, "used_graph_query")
        row["hp_rate"] = _rate(rows, "used_hierarchy_path")
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)


def write_results_md(path: Path, per_item: list[dict], by_dm: list[dict]) -> None:
    n = len(per_item)
    outcomes: dict[str, int] = defaultdict(int)
    for r in per_item:
        outcomes[r["outcome"]] += 1
    correct = [r for r in per_item if r["lenient"]]
    traversed = sum(r["trace_touches_witness"] for r in correct)
    lines = [
        "# Multi-hop reasoning results",
        "",
        f"Graded {n} agent runs (identity-based; run-scoped, not merged with "
        "one-hop tables).",
        "",
        "## Accuracy by domain x hop x model (lenient / strict)",
        "",
        "| domain | hop | model | reasoning | n | lenient | strict | reason_rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in by_dm:
        lines.append(
            f"| {r['domain']} | {r['hop']} | {r['model']} | {r['reasoning']} | "
            f"{r['n']} | {r['lenient']:.2f} | {r['strict']:.2f} | {r['reason_rate']:.2f} |"
        )
    lines += [
        "",
        "## Outcome breakdown",
        "",
        "| outcome | n |",
        "|---|---|",
    ]
    for k in ("graded", "abstained", "unresolved", "max_steps", "runtime_error"):
        lines.append(f"| {k} | {outcomes.get(k, 0)} |")
    lines += [
        "",
        "## Conservative interpretation",
        "",
        f"- Of {len(correct)} correct answers, {traversed} have a tool trace that "
        "referenced a witness IRI (source / intermediate / endpoint). The "
        f"remaining {len(correct) - traversed} answered correctly without any "
        "grounding tool call touching the path — treat these as likely "
        "parametric recall, not demonstrated multi-hop traversal.",
        "- `cartridge_reason` being available is not evidence of reasoning. See "
        "audit.csv (`trace_touches_witness`) before attributing a lift to "
        "graph traversal.",
        "- Retrieval/query failures, max-step exhaustion and abstentions are "
        "reported separately above and in per_item.csv, not folded into accuracy.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="Run directory")
    ap.add_argument("--equivalences", type=Path, default=DEFAULT_EQUIV)
    args = ap.parse_args()

    run = args.run if args.run.is_absolute() else ROOT / args.run
    if not (run / "raw").is_dir():
        raise SystemExit(f"no raw/ under {run}")

    per_item, _ = grade_run(run, args.equivalences)
    out = run / "grading"
    out.mkdir(exist_ok=True)
    write_csv(out / "per_item.csv", per_item)

    by_dm = aggregate(per_item, ["domain", "hop", "model", "reasoning"])
    acc = (
        by_dm
        + aggregate(per_item, ["domain", "hop", "modality"])
        + aggregate(per_item, ["domain", "hop", "family"])
        + aggregate(per_item, ["domain", "hop", "tool_strategy"])
    )
    write_csv(out / "accuracy.csv", acc)

    tool_use = aggregate(per_item, ["domain", "model", "reasoning"])
    # add failure counts to tool_use rows
    fail_by = defaultdict(lambda: {"query_failed": 0, "abstained": 0, "max_steps": 0})
    for r in per_item:
        k = (r["domain"], r["model"], r["reasoning"])
        fail_by[k]["query_failed"] += r["query_failed"]
        fail_by[k]["abstained"] += r["abstained"]
        fail_by[k]["max_steps"] += int(r["outcome"] == "max_steps")
    for row in tool_use:
        k = (row["domain"], row["model"], row["reasoning"])
        row.update(fail_by[k])
    write_csv(out / "tool_use.csv", tool_use)

    audit = [
        {
            "group": r["group"], "model": r["model"], "task_id": r["task_id"],
            "lenient": r["lenient"], "tool_strategy": r["tool_strategy"],
            "trace_touches_witness": r["trace_touches_witness"],
            "answer": r["answer"],
        }
        for r in per_item
    ]
    write_csv(out / "audit.csv", audit)

    write_results_md(out / "RESULTS.md", per_item, by_dm)
    print(f"graded {len(per_item)} rows -> {out}")
    for r in by_dm:
        print(f"  {r['domain']} hop{r['hop']} {r['model']}/{r['reasoning']}: "
              f"lenient={r['lenient']:.2f} strict={r['strict']:.2f} n={r['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
