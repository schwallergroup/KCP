"""Emit CSV / LaTeX tables from a run directory (A-B4)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from kcp.eval.stats import bootstrap_ci


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    return rows


def collect_factorial_records(run_dir: Path) -> list[dict[str, Any]]:
    root = Path(run_dir) / "factorial"
    rows: list[dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.glob("*/results.jsonl")):
            rows.extend(_read_jsonl(path))
    if not rows:
        rows = _read_jsonl(root / "results.jsonl")
    return rows


def accuracy_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        model = str(r.get("model") or (r.get("extra") or {}).get("model") or "?")
        mode = str(r.get("access_mode") or "?")
        domain = str(r.get("domain") or "?")
        buckets[(model, mode, domain)].append(r)
    out: list[dict[str, Any]] = []
    for (model, mode, domain), rows in sorted(buckets.items()):
        vals = [bool(r.get("correct")) for r in rows]
        ci = bootstrap_ci(vals, seed=0)
        correct_n = sum(1 for v in vals if v)
        tokens = sum(
            float(r.get("tokens_in") or 0) + float(r.get("tokens_out") or 0)
            for r in rows
        )
        tools = sum(float(r.get("tool_calls") or 0) for r in rows)
        walls = [
            float((r.get("extra") or {}).get("wall_clock_s") or 0.0) for r in rows
        ]
        n = len(rows)
        out.append(
            {
                "model": model,
                "access_mode": mode,
                "domain": domain,
                "n": int(ci["n"]),
                "accuracy": ci["mean"],
                "ci_low": ci["low"],
                "ci_high": ci["high"],
                "mean_tokens": (tokens / n) if n else None,
                "mean_wall_clock_s": (sum(walls) / n) if n else None,
                "tokens_per_correct": (tokens / correct_n) if correct_n else None,
                "tool_calls_per_correct": (tools / correct_n) if correct_n else None,
                "accuracy_per_kilotoken": (
                    (correct_n / n) / (tokens / 1000.0) if tokens > 0 else None
                ),
            }
        )
    return out


def annotation_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )
    for r in records:
        model = str(r.get("model") or (r.get("extra") or {}).get("model") or "?")
        mode = str(r.get("access_mode") or "?")
        extra = r.get("extra") or {}
        buckets[(model, mode)]["tp"] += int(extra.get("tp") or 0)
        buckets[(model, mode)]["fp"] += int(extra.get("fp") or 0)
        buckets[(model, mode)]["fn"] += int(extra.get("fn") or 0)
    out: list[dict[str, Any]] = []
    for (model, mode), c in sorted(buckets.items()):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r_ = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r_ / (p + r_)) if (p + r_) else 0.0
        out.append(
            {
                "model": model,
                "access_mode": mode,
                "precision": p,
                "recall": r_,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
    return out


def session_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, int], list[bool]] = defaultdict(list)
    for r in records:
        mode = str(r.get("access_mode") or "?")
        step = int((r.get("extra") or {}).get("step_index") or 0)
        buckets[(mode, step)].append(bool(r.get("correct")))
    out: list[dict[str, Any]] = []
    for (mode, step), vals in sorted(buckets.items()):
        ci = bootstrap_ci(vals, seed=0)
        out.append(
            {
                "access_mode": mode,
                "step_index": step,
                "n": int(ci["n"]),
                "accuracy": ci["mean"],
                "ci_low": ci["low"],
                "ci_high": ci["high"],
            }
        )
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, Any]], path: Path, *, caption: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("% empty\n", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\begin{tabular}{" + ("l" * len(cols)) + "}",
        r"\toprule",
        " & ".join(c.replace("_", r"\_") for c in cols) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def emit_tables(run_dir: str | Path, out_dir: str | Path | None = None) -> Path:
    run = Path(run_dir)
    out = Path(out_dir) if out_dir else run / "tables"
    out.mkdir(parents=True, exist_ok=True)

    fac = collect_factorial_records(run)
    acc = accuracy_table(fac)
    write_csv(acc, out / "factorial_accuracy.csv")
    write_latex(acc, out / "factorial_accuracy.tex", caption="Factorial accuracy")

    ann_rows: list[dict[str, Any]] = []
    ann_root = run / "annotation"
    if ann_root.is_dir():
        for path in sorted(ann_root.glob("*/results.jsonl")):
            ann_rows.extend(_read_jsonl(path))
    if not ann_rows:
        ann_rows = _read_jsonl(ann_root / "results.jsonl")
    ann = annotation_table(ann_rows)
    write_csv(ann, out / "annotation_prf.csv")
    write_latex(ann, out / "annotation_prf.tex", caption="Annotation P/R/F1")

    sess = session_table(_read_jsonl(run / "session" / "results.jsonl"))
    write_csv(sess, out / "session_by_step.csv")
    write_latex(sess, out / "session_by_step.tex", caption="Session accuracy by step")
    return out
