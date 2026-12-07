"""Tool-call statistics for a set of traces.

Frequency, depth (n_steps), first/last tool, per-tool error rate, hallucinated
(invalid) tool usage, consecutive-repeat "looping", post-error behavior, and the
native-vs-fallback / retry / record-error summary. Produces one multi-panel figure
plus a flat stats CSV.
"""

from __future__ import annotations

import csv
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kcp.bench.figures import style as mpf
from kcp.bench.traces.load import INVALID_STATE, REAL_TOOLS, Trace
from kcp.bench.traces.viz import get_plt, save, style_axis


@dataclass
class ToolStats:
    n_traces: int = 0
    n_agentic: int = 0
    tool_calls: Counter = field(default_factory=Counter)  # normalized state -> calls
    raw_tool_calls: Counter = field(default_factory=Counter)  # raw name -> calls
    tool_errors: Counter = field(default_factory=Counter)  # state -> errored calls
    first_tool: Counter = field(default_factory=Counter)
    last_tool: Counter = field(default_factory=Counter)
    repeats: Counter = field(default_factory=Counter)  # state -> consecutive-repeat count
    post_error_next: Counter = field(default_factory=Counter)  # what follows an errored step
    fallback: Counter = field(default_factory=Counter)
    rec_error: Counter = field(default_factory=Counter)
    error_types: Counter = field(default_factory=Counter)  # (state, error_msg) -> count
    nsteps: list[int] = field(default_factory=list)
    retries: list[int] = field(default_factory=list)
    n_with_invalid: int = 0
    total_calls: int = 0
    total_errored_calls: int = 0

    @property
    def invalid_calls(self) -> int:
        return self.tool_calls.get(INVALID_STATE, 0)


def compute(traces: Sequence[Trace]) -> ToolStats:
    st = ToolStats()
    for tr in traces:
        st.n_traces += 1
        if tr.steps:
            st.n_agentic += 1
            st.first_tool[tr.steps[0].state] += 1
            st.last_tool[tr.steps[-1].state] += 1
        else:
            st.first_tool["<none>"] += 1
            st.last_tool["<none>"] += 1
        st.nsteps.append(len(tr.steps))
        st.retries.append(tr.retry_count)
        if tr.fallback_reason:
            st.fallback[tr.fallback_reason] += 1
        else:
            st.fallback["native"] += 1
        st.rec_error[tr.error or "<ok>"] += 1
        if tr.has_invalid_tool():
            st.n_with_invalid += 1
        prev_state = None
        for step in tr.steps:
            st.tool_calls[step.state] += 1
            st.raw_tool_calls[step.tool] += 1
            st.total_calls += 1
            if not step.ok:
                st.tool_errors[step.state] += 1
                st.total_errored_calls += 1
                st.error_types[(step.state, step.error or "?")] += 1
            if prev_state == step.state:
                st.repeats[step.state] += 1
            prev_state = step.state
        # post-error behavior: state following an errored step
        for a, b in zip(tr.steps, tr.steps[1:], strict=False):
            if not a.ok:
                st.post_error_next[b.state] += 1
    return st


def _err_rate(st: ToolStats, state: str) -> float:
    calls = st.tool_calls.get(state, 0)
    return st.tool_errors.get(state, 0) / calls if calls else 0.0


def _count_axis(ax):
    """Despine + horizontal grid for a count axis (auto y-ticks, unlike style_axis
    which forces 0..1 accuracy ticks)."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=mpf.GRID, lw=0.8)
    ax.xaxis.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(mpf.MUTED)
    ax.tick_params(colors=mpf.MUTED, length=0)


def make_figure(st: ToolStats, out: Path, title: str = "") -> None:
    plt = get_plt()
    colors = mpf.plasma_at([0.15, 0.45, 0.7, 0.88])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle(title, fontsize=21, y=0.99)

    # (1) tool call counts
    ax = axes[0][0]
    order = [t for t in REAL_TOOLS if st.tool_calls.get(t)] + (
        [INVALID_STATE] if st.tool_calls.get(INVALID_STATE) else []
    )
    vals = [st.tool_calls[t] for t in order]
    bar_colors = [colors[0] if t != INVALID_STATE else "#d1495b" for t in order]
    ax.bar(range(len(order)), vals, color=bar_colors)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right", fontsize=14)
    ax.set_ylabel("calls", fontsize=16)
    ax.set_title("Tool-call frequency", fontsize=18)
    _count_axis(ax)
    ax.set_ylim(0, max(vals) * 1.15 if vals else 1)
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=11)

    # (2) n_steps histogram
    ax = axes[0][1]
    if st.nsteps:
        lo, hi = min(st.nsteps), max(st.nsteps)
        bins = range(lo, hi + 2)
        ax.hist(st.nsteps, bins=bins, color=colors[1], align="left", rwidth=0.85)
    med = statistics.median(st.nsteps) if st.nsteps else 0
    ax.set_xlabel("tool steps per item", fontsize=16)
    ax.set_ylabel("items", fontsize=16)
    ax.set_title(f"Trace depth (median={med:g})", fontsize=18)
    _count_axis(ax)

    # (3) first-tool distribution
    ax = axes[1][0]
    ft = st.first_tool.most_common()
    labels = [k for k, _ in ft]
    vals = [v for _, v in ft]
    ax.bar(range(len(labels)), vals, color=colors[2])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=14)
    ax.set_ylabel("items", fontsize=16)
    ax.set_title("First tool called", fontsize=18)
    _count_axis(ax)
    ax.set_ylim(0, max(vals) * 1.15 if vals else 1)

    # (4) per-tool error rate
    ax = axes[1][1]
    err_order = [t for t in list(REAL_TOOLS) + [INVALID_STATE] if st.tool_calls.get(t)]
    rates = [_err_rate(st, t) for t in err_order]
    ax.bar(range(len(err_order)), rates, color="#d1495b")
    ax.set_xticks(range(len(err_order)))
    ax.set_xticklabels(err_order, rotation=35, ha="right", fontsize=14)
    ax.set_ylabel("error rate", fontsize=16)
    ax.set_title("Per-tool error rate", fontsize=18)
    style_axis(ax, ymax=1.0)
    for i, v in enumerate(rates):
        if v > 0:
            ax.text(i, v, f"{v * 100:.0f}%", ha="center", va="bottom", fontsize=11)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out)


def write_csv(st: ToolStats, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    med = statistics.median(st.nsteps) if st.nsteps else 0
    mean = statistics.fmean(st.nsteps) if st.nsteps else 0
    rows: list[tuple[str, Any]] = [
        ("n_traces", st.n_traces),
        ("n_agentic", st.n_agentic),
        ("total_calls", st.total_calls),
        ("total_errored_calls", st.total_errored_calls),
        ("overall_error_rate", f"{(st.total_errored_calls / st.total_calls if st.total_calls else 0):.4f}"),
        ("invalid_tool_calls", st.invalid_calls),
        ("items_with_invalid_tool", st.n_with_invalid),
        ("items_with_invalid_tool_frac", f"{(st.n_with_invalid / st.n_traces if st.n_traces else 0):.4f}"),
        ("nsteps_min", min(st.nsteps) if st.nsteps else 0),
        ("nsteps_median", med),
        ("nsteps_mean", f"{mean:.3f}"),
        ("nsteps_max", max(st.nsteps) if st.nsteps else 0),
        ("mean_retry_count", f"{(statistics.fmean(st.retries) if st.retries else 0):.4f}"),
    ]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in rows:
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["tool", "calls", "errors", "error_rate", "consecutive_repeats"])
        for t in list(REAL_TOOLS) + [INVALID_STATE]:
            if st.tool_calls.get(t):
                w.writerow(
                    [t, st.tool_calls[t], st.tool_errors.get(t, 0), f"{_err_rate(st, t):.4f}", st.repeats.get(t, 0)]
                )
        w.writerow([])
        w.writerow(["raw_tool_name", "calls"])
        for name, c in st.raw_tool_calls.most_common():
            w.writerow([name, c])
        w.writerow([])
        w.writerow(["first_tool", "items"])
        for k, v in st.first_tool.most_common():
            w.writerow([k, v])
        w.writerow(["last_tool", "items"])
        for k, v in st.last_tool.most_common():
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["fallback_reason", "items"])
        for k, v in st.fallback.most_common():
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["record_error", "items"])
        for k, v in st.rec_error.most_common():
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["error_state", "error_msg", "count"])
        for (state, msg), c in st.error_types.most_common():
            w.writerow([state, msg, c])
        w.writerow([])
        w.writerow(["post_error_next_tool", "count"])
        for k, v in st.post_error_next.most_common():
            w.writerow([k, v])
