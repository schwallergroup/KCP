"""Grade raw benchmark records into ``per_item.csv`` and ``accuracy.csv``.

Acid-base answers go through :class:`~kcp.eval.grade.AcidBaseGrader`, rxclass and
multi-hop answers through :class:`~kcp.eval.grade.RxClassGrader`. ``accuracy.csv``
reports, per (benchmark, arm, model, scope, group), the per-run accuracy averaged
over runs (``*_mean``) and its sample SD across runs (``*_sd``). ``scope=common``
restricts every cell to the items that all arms and models of that benchmark
completed.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from kcp.bench.config import BENCHMARKS, NAME_EQUIVALENCES, RAW_ROOT, cartridge_for
from kcp.datasets.io import iter_jsonl
from kcp.eval.grade import AcidBaseGrader, RxClassGrader, Verdict
from kcp.eval.resolve import NameResolver

VERDICT_FIELDS = (
    "lenient",
    "strict",
    "naive",
    "route",
    "unresolved",
    "ambiguous",
    "abstained",
    "precision",
    "recall",
    "f1",
    "detail",
)


def _truthy(v: Any) -> bool:
    return v in (True, "True", "true", 1, "1")


def tool_strategy(rec: dict[str, Any]) -> str:
    if rec.get("used_hierarchy_path"):
        return "hierarchy_path"
    if rec.get("used_reason"):
        return "reason_other"
    if rec.get("used_graph_query"):
        return "graph_query"
    return "no_grounding_tool"


def trace_touches_witness(rec: dict[str, Any], task: dict[str, Any]) -> bool:
    witnesses = {str(w) for w in (task.get("witness_iris") or []) if w}
    if not witnesses:
        return False
    for step in rec.get("tool_trace") or []:
        blob = json.dumps(step.get("args") or {}, default=str)
        if any(w in blob for w in witnesses):
            return True
    return False


class Graders:
    """Identity graders shared by the open-weight matrix and the frontier runs."""

    def __init__(self) -> None:
        self.acid = AcidBaseGrader(NameResolver.from_json(NAME_EQUIVALENCES))
        self.rx = RxClassGrader.from_cartridge(cartridge_for("rxclass") / "ontology" / "abox.ttl")

    def __call__(self, answer: str, task: dict[str, Any]) -> Verdict:
        grader = self.acid if task["_benchmark"] == "acidbase" else self.rx
        return grader.grade(answer, task)


def raw_files(raw_root: Path) -> list[Path]:
    return sorted([*raw_root.rglob("run*.jsonl"), *raw_root.rglob("run*.jsonl.gz")])


def latest_records(raw_root: Path) -> list[dict[str, Any]]:
    """One record per (benchmark, arm, model, run, item).

    A resumed run appends a retry after an errored record; keep the last
    error-free record, or the last errored one if every attempt failed.
    """
    latest: dict[tuple, dict[str, Any]] = {}
    for path in raw_files(raw_root):
        for rec in iter_jsonl(path):
            key = (rec["benchmark"], rec["arm"], rec["model_short"], rec["run_index"], rec["item_id"])
            prev = latest.get(key)
            if prev is None or not rec.get("error") or prev.get("error"):
                latest[key] = rec

    return list(latest.values())


def grade_all(tasks: dict[str, dict[str, Any]], raw_root: Path = RAW_ROOT) -> list[dict[str, Any]]:
    grade = Graders()
    rows: list[dict[str, Any]] = []
    for rec in latest_records(raw_root):
        task = tasks.get(rec["item_id"])
        if task is None:
            raise KeyError(f"raw record for unknown item_id {rec['item_id']!r}")
        answer = str(rec.get("answer") or "")
        verdict = grade(answer, task)
        vd = asdict(verdict)
        r_content = rec.get("reasoning_content") or ""
        r_text = rec.get("reasoning_text") or ""
        row = {
            "arm": rec["arm"],
            "benchmark": rec["benchmark"],
            "model": rec["model_short"],
            "run_index": rec["run_index"],
            "temperature": rec["temperature"],
            "item_id": rec["item_id"],
            "suite": rec["suite"],
            "group": rec["group"],
            "family": rec["family"],
            "hop": rec["hop"],
            "modality": rec["modality"],
            "input_form": rec["input_form"],
            "output_form": rec["output_form"],
            "response_chars": len(answer),
            **{k: vd[k] for k in VERDICT_FIELDS},
            "resolved": "|".join(verdict.resolved),
            "gold": "|".join(verdict.gold),
            "reasoning_mode": rec.get("reasoning_mode", ""),
            "reasoning_chars": len(r_content) + len(r_text),
            "has_reasoning": bool(r_content or r_text),
            "tool_strategy": tool_strategy(rec),
            "used_reason": bool(rec.get("used_reason")),
            "used_graph_query": bool(rec.get("used_graph_query")),
            "used_hierarchy_path": bool(rec.get("used_hierarchy_path")),
            "trace_touches_witness": trace_touches_witness(rec, task),
            "tokens_in": rec.get("tokens_in", 0),
            "tokens_out": rec.get("tokens_out", 0),
            "latency_s": rec.get("latency_s", 0.0),
            "n_steps": rec.get("n_steps", 0),
            "error": rec.get("error") or "",
        }
        rows.append(row)
    return rows


def common_ids(rows, benchmark: str) -> set[str]:
    cells = defaultdict(set)
    for r in rows:
        if r["benchmark"] == benchmark:
            cells[(r["arm"], r["model"])].add(r["item_id"])
    return set.intersection(*cells.values()) if cells else set()


def summarize(rows) -> list[dict[str, Any]]:
    """Per (benchmark,arm,model,group,scope): per-run accuracy, then mean & SD
    across runs — the across-run error bars the plan specifies."""
    shared = {b: common_ids(rows, b) for b in BENCHMARKS}
    # bucket -> run_index -> list of item rows
    buckets: dict[tuple, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        bench = r["benchmark"]
        for scope in ("full", "common"):
            if scope == "common" and r["item_id"] not in shared.get(bench, set()):
                continue
            for grp in ("all", r["group"]):
                key = (bench, r["arm"], r["model"], scope, grp)
                buckets[key][r["run_index"]].append(r)

    out: list[dict[str, Any]] = []
    for (bench, arm, model, scope, grp), by_run in sorted(buckets.items()):
        entry: dict[str, Any] = {
            "benchmark": bench,
            "arm": arm,
            "model": model,
            "scope": scope,
            "group": grp,
            "n_runs": len(by_run),
            "n_items": max((len(v) for v in by_run.values()), default=0),
        }
        for metric in ("lenient", "strict", "naive"):
            per_run = [sum(_truthy(i[metric]) for i in items) / len(items) for items in by_run.values() if items]
            mean = statistics.fmean(per_run) if per_run else 0.0
            sd = statistics.stdev(per_run) if len(per_run) > 1 else 0.0
            entry[f"{metric}_mean"] = round(mean, 4)
            entry[f"{metric}_sd"] = round(sd, 4)
        # pooled auxiliary rates (across all runs)
        allitems = [i for items in by_run.values() for i in items]
        for flag in ("unresolved", "ambiguous", "abstained", "has_reasoning", "trace_touches_witness"):
            entry[f"{flag}_rate"] = (
                round(sum(_truthy(i[flag]) for i in allitems) / len(allitems), 4) if allitems else 0.0
            )
        for col in ("tokens_out", "latency_s", "n_steps"):
            vals = [float(i[col] or 0) for i in allitems]
            entry[f"{col}_mean"] = round(sum(vals) / len(vals), 2) if vals else 0.0
        out.append(entry)
    return out


def write_csv(path: Path, rows) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def grade(out_dir: Path, raw_root: Path = RAW_ROOT) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Grade everything under ``raw_root`` and write the two CSVs into ``out_dir``."""
    from kcp.bench.tasks import load_all_tasks

    rows = grade_all(load_all_tasks(), raw_root)
    accuracy = summarize(rows)
    write_csv(out_dir / "per_item.csv", rows)
    write_csv(out_dir / "accuracy.csv", accuracy)
    return rows, accuracy


def print_summary(accuracy: list[dict[str, Any]]) -> None:
    for bench in BENCHMARKS:
        cells = [e for e in accuracy if e["benchmark"] == bench and e["scope"] == "full" and e["group"] == "all"]
        if cells:
            print(f"\n{bench} (strict accuracy, mean ± SD over runs)")
        for e in cells:
            print(
                f"  {e['arm']:9s} {e['model']:9s} n={e['n_items']:3d} runs={e['n_runs']} "
                f"{e['strict_mean']:.3f} ± {e['strict_sd']:.3f}"
            )
