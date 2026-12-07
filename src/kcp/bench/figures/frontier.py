"""Frontier-model figures (single API runs, so error bars are Wilson 95% CIs)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from kcp.bench.config import BENCHMARKS
from kcp.bench.figures.style import (
    ARM_COLORS,
    BENCH_LABEL,
    INK,
    LABEL_FS,
    LEG_FS,
    MUTED,
    SUB_FS,
    SUITE_LABEL,
    SUITE_ORDER,
    TICK_FS,
    TITLE_FS,
    bar_with_ci,
    finish_axis,
    hop_title,
    plasma_at,
    plt,
    save,
    truthy,
    wilson_bar,
)
from kcp.bench.frontier import FRONTIER_ORDER

Rows = list[dict[str, Any]]

MODE_LABEL = {"flat_rag": "RAG", "cartridge": "Cartridge", "cartridge_reason": "Cartridge+Reason"}
MODE_ORDER = ("RAG", "Cartridge", "Cartridge+Reason")
MODE_COLORS = dict(zip(MODE_ORDER, plasma_at([0.15, 0.55, 0.82]), strict=True))
MODEL_COLORS = dict(zip(FRONTIER_ORDER, plasma_at([0.15, 0.55, 0.82]), strict=True))
MULTIHOP = ("rxclass_2hop", "rxclass_3hop")


def _grouped(ax, groups, series, colors, cells: dict[tuple[str, str], Rows], ymax: float = 1.18) -> None:
    width = 0.82 / len(series)
    for si, s in enumerate(series):
        offset = (si - (len(series) - 1) / 2) * width
        for gi, g in enumerate(groups):
            items = cells.get((s, g))
            if not items:
                continue
            k = sum(truthy(i["strict"]) for i in items)
            bar_with_ci(
                ax, gi + offset, *wilson_bar(k, len(items)), width * 0.9, colors[s], label=s if gi == 0 else None
            )
    finish_axis(ax, len(groups), ymax=ymax)


def _legend_top(ax, y: float = 1.11) -> None:
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=LEG_FS, bbox_to_anchor=(0.5, y))


def _single(groups, ticklabels, series, colors, cells, title: str, out: Path, size=(13.5, 6.4)) -> None:
    fig, ax = plt.subplots(figsize=size)
    _grouped(ax, groups, series, colors, cells)
    ax.set_xticklabels(ticklabels, fontsize=TICK_FS, color=INK)
    ax.set_ylabel("Accuracy", fontsize=LABEL_FS, color=MUTED)
    _legend_top(ax)
    fig.suptitle(title, fontsize=TITLE_FS, color=INK, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out)


def _multihop_panels(cells_for, series, colors, title: str, out: Path) -> None:
    fig, axes = plt.subplots(len(MULTIHOP), 1, figsize=(12.5, 5.7 * len(MULTIHOP)), sharex=True, squeeze=False)
    for ax, bench in zip(axes[:, 0], MULTIHOP, strict=True):
        _grouped(ax, FRONTIER_ORDER, series, colors, cells_for(bench))
        ax.set_xticklabels(FRONTIER_ORDER, fontsize=TICK_FS, color=INK)
        ax.set_ylabel("Accuracy", fontsize=LABEL_FS, color=MUTED)
        ax.set_title(hop_title(bench), fontsize=SUB_FS, color=INK, pad=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=LEG_FS, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=TITLE_FS, color=INK, y=1.06)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out)


def tool_modes(frontier: Rows, out: Path) -> None:
    def cells_for(bench: str):
        cells: dict[tuple[str, str], Rows] = defaultdict(list)
        for r in frontier:
            if r["benchmark"] == bench and r["setting"] in MODE_LABEL:
                cells[(MODE_LABEL[r["setting"]], r["model"])].append(r)
        return cells

    _multihop_panels(cells_for, MODE_ORDER, MODE_COLORS, "Frontier Models by Tool Mode (Multi-Hop RxClass)", out)


def frontier_arms(frontier: Rows, out: Path) -> None:
    """Closed book / RAG / Cartridge (= cartridge_reason), mirroring the open-weight figure."""
    arm_of = {"closed_book": "Closed Book", "flat_rag": "RAG", "cartridge_reason": "Cartridge"}

    def cells_for(bench: str):
        cells: dict[tuple[str, str], Rows] = defaultdict(list)
        for r in frontier:
            if r["benchmark"] == bench and r["setting"] in arm_of:
                cells[(arm_of[r["setting"]], r["model"])].append(r)
        return cells

    _multihop_panels(cells_for, tuple(arm_of.values()), ARM_COLORS, "Frontier Multi-Hop Accuracy", out)


def closed_book(frontier: Rows, out_dir: Path) -> None:
    cb = [r for r in frontier if r["setting"] == "closed_book"]
    by_bench: dict[tuple[str, str], Rows] = defaultdict(list)
    by_suite: dict[tuple[str, str], Rows] = defaultdict(list)
    for r in cb:
        by_bench[(r["model"], r["benchmark"])].append(r)
        if r["benchmark"] == "acidbase":
            by_suite[(r["model"], r["suite"])].append(r)
    _single(
        BENCHMARKS,
        [BENCH_LABEL[b] for b in BENCHMARKS],
        FRONTIER_ORDER,
        MODEL_COLORS,
        by_bench,
        "Frontier Closed-Book Accuracy",
        out_dir / "fig_api_closed_book.png",
    )
    _single(
        SUITE_ORDER,
        [SUITE_LABEL[s] for s in SUITE_ORDER],
        FRONTIER_ORDER,
        MODEL_COLORS,
        by_suite,
        "Frontier Acid–Base by Representation",
        out_dir / "fig_api_acidbase_modality.png",
    )


def frontier_vs_open(open_rows: Rows, frontier: Rows, out: Path) -> None:
    """Frontier closed book (pooled over models) vs. open-weight closed book and cartridge."""
    series = {
        "Frontier (closed-book)": plasma_at([0.60])[0],
        "Open-source Closed Book": ARM_COLORS["Closed Book"],
        "Open-source Cartridge": ARM_COLORS["Cartridge"],
    }
    ok = [r for r in open_rows if r["error"] in ("", "None")]
    cells: dict[tuple[str, str], Rows] = defaultdict(list)
    for r in frontier:
        if r["setting"] == "closed_book":
            cells[("Frontier (closed-book)", r["benchmark"])].append(r)
    for r in ok:
        if r["arm"] == "one_shot":
            cells[("Open-source Closed Book", r["benchmark"])].append(r)
        elif r["arm"] == "cartridge":
            cells[("Open-source Cartridge", r["benchmark"])].append(r)

    fig, ax = plt.subplots(figsize=(14, 6.6))
    _grouped(ax, BENCHMARKS, tuple(series), series, cells)
    ax.set_xticklabels([BENCH_LABEL[b] for b in BENCHMARKS], fontsize=TICK_FS, color=INK)
    ax.set_ylabel("Accuracy", fontsize=LABEL_FS, color=MUTED)
    _legend_top(ax, 1.12)
    fig.suptitle("Frontier vs Open-Source", fontsize=TITLE_FS, color=INK, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out)


def render(open_rows: Rows, frontier: Rows, out_dir: Path) -> None:
    tool_modes(frontier, out_dir / "fig_api_tool_modes.png")
    frontier_arms(frontier, out_dir / "fig_api_frontier_arms.png")
    closed_book(frontier, out_dir)
    frontier_vs_open(open_rows, frontier, out_dir / "fig_frontier_vs_opensource.png")
