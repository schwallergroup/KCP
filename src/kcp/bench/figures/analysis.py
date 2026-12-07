"""Cartridge-arm behaviour: which tools models reach for, and whether traversal pays off."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from kcp.bench.config import MODEL_ORDER
from kcp.bench.figures.style import (
    INK,
    LABEL_FS,
    LEG_FS,
    MUTED,
    SUB_FS,
    TICK_FS,
    TITLE_FS,
    VAL_FS,
    plasma_at,
    plt,
    save,
    style_axis,
    truthy,
)

Rows = list[dict[str, Any]]


def _rate(items: Rows, field: str = "strict") -> float:
    return statistics.fmean(truthy(i[field]) for i in items) if items else 0.0


def _tool_use(ax, rows: Rows) -> None:
    tools = (("reason tool", "used_reason"), ("graph_query tool", "used_graph_query"))
    colors = plasma_at([0.30, 0.72])
    width = 0.82 / len(tools)
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in rows)]
    for si, (label, field) in enumerate(tools):
        offset = (si - (len(tools) - 1) / 2) * width
        xs = [i + offset for i in range(len(models))]
        ys = [_rate([r for r in rows if r["model"] == m], field) for m in models]
        ax.bar(xs, ys, width * 0.9, color=colors[si], label=label)
        for x, y in zip(xs, ys, strict=True):
            ax.text(x, y + 0.02, f"{y:.2f}", ha="center", va="bottom", fontsize=VAL_FS, color=INK)
    style_axis(ax, ymax=1.32)
    ax.tick_params(axis="both", labelsize=TICK_FS, length=0)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=TICK_FS, color=INK)
    ax.set_ylabel("Fraction of items using tool", fontsize=LABEL_FS, color=MUTED)
    ax.set_title("Tool-Use Decisions", fontsize=SUB_FS, color=INK, pad=8)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=LEG_FS, bbox_to_anchor=(0.5, 1.0))


def _witness_audit(ax, rows: Rows) -> None:
    """Multi-hop: accuracy when the tool trace touched a witness-path IRI vs. not."""
    mh = [r for r in rows if r["benchmark"] in ("rxclass_2hop", "rxclass_3hop")]
    touched = [r for r in mh if truthy(r["trace_touches_witness"])]
    untouched = [r for r in mh if not truthy(r["trace_touches_witness"])]
    correct = [r for r in mh if truthy(r["strict"])]
    bars = [
        ("trace touched\nwitness IRI", _rate(touched), len(touched)),
        ("trace did NOT\ntouch witness", _rate(untouched), len(untouched)),
        ("share of correct\nans. that traversed", _rate(correct, "trace_touches_witness"), len(correct)),
    ]
    colors = plasma_at([0.80, 0.20, 0.50])
    for i, (_, y, n) in enumerate(bars):
        ax.bar(i, y, 0.62, color=colors[i])
        ax.text(i, y + 0.025, f"{y:.2f}", ha="center", va="bottom", fontsize=VAL_FS, color=INK)
        ax.text(i, 0.04, f"n={n}", ha="center", va="bottom", fontsize=TICK_FS - 3, color="white")
    style_axis(ax, ymax=1.16)
    ax.tick_params(axis="both", labelsize=TICK_FS, length=0)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=TICK_FS - 2, color=INK)
    ax.set_ylabel("Strict accuracy  /  share", fontsize=LABEL_FS, color=MUTED)
    ax.set_title("Graph Traversal vs Correctness", fontsize=SUB_FS, color=INK, pad=8)


def render(rows: Rows, out_dir: Path) -> None:
    cart = [r for r in rows if r["arm"] == "cartridge" and r["error"] in ("", "None")]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    _tool_use(axes[0], cart)
    _witness_audit(axes[1], cart)
    fig.suptitle("Reasoning-Trace Analysis", fontsize=TITLE_FS, color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir / "fig_reasoning_analysis.png")
