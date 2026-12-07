"""Overall-behavior analysis: join per-item correctness to behavioral signals.

Joins the graded ``per_item.csv`` snapshot (strict/lenient/naive) to each trace on
(item_id, arm, model, run_index) and reports accuracy conditioned on behavior:
tool strategy, trace depth, self-correction (backtrack) presence, hallucinated-tool
usage, and grounding faithfulness. Degrades gracefully if grading hasn't produced
per_item.csv yet.
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from kcp.bench.figures import style as mpf
from kcp.bench.traces.iri_grounding import canon, parse_sparql
from kcp.bench.traces.load import Trace
from kcp.bench.traces.viz import get_plt, save, style_axis


def tool_strategy(tr: Trace) -> str:
    """Mirror :func:`kcp.bench.grade.tool_strategy` on the trace's flags."""
    rec = tr.rec
    if rec.get("used_hierarchy_path"):
        return "hierarchy_path"
    if rec.get("used_reason"):
        return "reason_other"
    if rec.get("used_graph_query"):
        return "graph_query"
    return "no_grounding_tool"


def nsteps_bucket(n: int) -> str:
    if n == 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 4:
        return "3-4"
    if n <= 6:
        return "5-6"
    return "7+"


def item_faithful(tr: Trace) -> bool | None:
    """True/False grounding faithfulness for items with cites + a query; else None."""
    cited = {canon(x) for x in tr.retrieved_iris}
    if not cited:
        return None
    entities: set[str] = set()
    had_query = False
    for step in tr.steps:
        if step.tool == "graph_query":
            sparql = str(step.args.get("sparql", ""))
            if sparql:
                had_query = True
                ents, _ = parse_sparql(sparql)
                entities |= ents
    if not had_query:
        return None
    return cited <= entities if cited else False


def accuracy_by(
    joined: list[dict], key_fn: Callable[[dict], object], metric: str = "strict"
) -> dict[object, tuple[int, float]]:
    buckets: dict[object, list[int]] = defaultdict(list)
    for row in joined:
        val = key_fn(row)
        if val is None:
            continue
        buckets[val].append(1 if row[metric] else 0)
    return {k: (len(v), statistics.fmean(v)) for k, v in buckets.items() if v}


def build_joined(traces: Sequence[Trace], correctness: dict, reasoning_by_key: dict | None = None) -> list[dict]:
    reasoning_by_key = reasoning_by_key or {}
    joined: list[dict] = []
    for tr in traces:
        corr = correctness.get(tr.join_key())
        if corr is None:
            continue
        rk = reasoning_by_key.get(tr.join_key(), {})
        joined.append(
            {
                "strict": corr["strict"],
                "lenient": corr["lenient"],
                "naive": corr["naive"],
                "tool_strategy": tool_strategy(tr),
                "nsteps_bucket": nsteps_bucket(len(tr.steps)),
                "has_invalid_tool": "invalid" if tr.has_invalid_tool() else "clean",
                "faithful": (
                    None if item_faithful(tr) is None else ("faithful" if item_faithful(tr) else "unfaithful")
                ),
                "has_backtrack": (None if not rk else ("backtrack" if rk.get("has_backtrack") else "no_backtrack")),
            }
        )
    return joined


_PANELS = [
    (
        "tool_strategy",
        "By tool strategy",
        ["semantic-first", "graph_query", "reason_other", "hierarchy_path", "no_grounding_tool"],
    ),
    ("nsteps_bucket", "By trace depth", ["0", "1-2", "3-4", "5-6", "7+"]),
    ("has_backtrack", "By self-correction", ["no_backtrack", "backtrack"]),
    ("has_invalid_tool", "By hallucinated tool", ["clean", "invalid"]),
]


def make_figure(joined: list[dict], out: Path, title: str = "", metric: str = "strict") -> None:
    plt = get_plt()
    color = mpf.plasma_at([0.45])[0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle(f"{title}   —   {metric} accuracy by behavior", fontsize=21, y=0.99)
    for ax, (field_name, ptitle, order) in zip(axes.flat, _PANELS, strict=False):
        acc = accuracy_by(joined, lambda r, f=field_name: r[f], metric)
        cats = [c for c in order if c in acc] + [c for c in acc if c not in order]
        if not cats:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(ptitle, fontsize=18)
            continue
        vals = [acc[c][1] for c in cats]
        ns = [acc[c][0] for c in cats]
        ax.bar(range(len(cats)), vals, color=color)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=25, ha="right", fontsize=14)
        ax.set_title(ptitle, fontsize=18)
        ax.set_ylabel(f"{metric} accuracy", fontsize=15)
        style_axis(ax, ymax=1.0)
        for i, (v, n) in enumerate(zip(vals, ns, strict=False)):
            ax.text(i, v, f"{v * 100:.0f}%\nn={n}", ha="center", va="bottom", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out)


def write_csv(joined: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n_joined", len(joined)])
        for metric in ("strict", "lenient", "naive"):
            overall = statistics.fmean([1 if r[metric] else 0 for r in joined]) if joined else 0
            w.writerow([f"overall_{metric}", f"{overall:.4f}"])
        for field_name, ptitle, _order in _PANELS:
            w.writerow([])
            w.writerow([ptitle, "n", "strict_acc", "lenient_acc", "naive_acc"])
            keys = accuracy_by(joined, lambda r, f=field_name: r[f], "strict")
            for cat in keys:
                row = [cat, keys[cat][0]]
                for metric in ("strict", "lenient", "naive"):
                    a = accuracy_by(joined, lambda r, f=field_name: r[f], metric).get(cat)
                    row.append(f"{a[1]:.4f}" if a else "")
                w.writerow(row)
