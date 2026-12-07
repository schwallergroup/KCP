"""Open-weight model figures: arm comparison per benchmark and per facet.

Bar height is strict accuracy averaged over the three runs. Error bars are the 95%
Wilson interval for that mean at the benchmark's item count.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from kcp.bench.config import MODEL_ORDER
from kcp.bench.figures.style import (
    ARM_COLORS,
    ARM_LABEL,
    ARM_ORDER,
    FAMILY_ORDER,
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
    mean_over_runs,
    model_label,
    plt,
    save,
    wilson,
)

Rows = list[dict[str, Any]]


def _draw(ax, groups, cells: dict[tuple[str, str], Rows], metric: str = "strict") -> None:
    """Grouped bars: one group per entry of ``groups``, one bar per arm."""
    width = 0.82 / len(ARM_ORDER)
    for si, arm in enumerate(ARM_ORDER):
        offset = (si - (len(ARM_ORDER) - 1) / 2) * width
        first = next((gi for gi, g in enumerate(groups) if cells.get((arm, g))), -1)
        for gi, g in enumerate(groups):
            items = cells.get((arm, g))
            if not items:
                continue
            mean, _, n = mean_over_runs(items, metric)
            lo, hi = wilson(round(mean * n), n)
            bar_with_ci(
                ax,
                gi + offset,
                mean,
                max(0.0, mean - lo),
                max(0.0, hi - mean),
                width * 0.9,
                ARM_COLORS[arm],
                label=arm if gi == first else None,
            )
    finish_axis(ax, len(groups))


def _cells(rows: Rows, facet: str) -> dict[tuple[str, str], Rows]:
    cells: dict[tuple[str, str], Rows] = defaultdict(list)
    for r in rows:
        cells[(ARM_LABEL[r["arm"]], r[facet])].append(r)
    return cells


def _models(rows: Rows) -> list[str]:
    have = {r["model"] for r in rows}
    return [m for m in MODEL_ORDER if m in have]


def _single_panel(rows: Rows, facet: str, groups, ticklabels, title: str, out: Path, width: float) -> None:
    fig, ax = plt.subplots(figsize=(width, 6.4))
    _draw(ax, groups, _cells(rows, facet))
    ax.set_xticklabels(ticklabels, fontsize=TICK_FS, color=INK)
    ax.set_ylabel("Accuracy", fontsize=LABEL_FS, color=MUTED)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=LEG_FS, bbox_to_anchor=(0.5, 1.11))
    fig.suptitle(title, fontsize=TITLE_FS, color=INK, y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out)


def arm_by_model(rows: Rows, bench: str, title: str, out: Path) -> None:
    brows = [r for r in rows if r["benchmark"] == bench]
    if brows:
        models = _models(brows)
        _single_panel(brows, "model", models, [model_label(m) for m in models], title, out, 13.5)


def multihop(rows: Rows, out: Path) -> None:
    """2-hop and 3-hop panels stacked vertically so on-bar values stay legible."""
    benches = [b for b in ("rxclass_2hop", "rxclass_3hop") if any(r["benchmark"] == b for r in rows)]
    if not benches:
        return
    fig, axes = plt.subplots(len(benches), 1, figsize=(13.5, 5.7 * len(benches)), sharex=True, squeeze=False)
    for ax, bench in zip(axes[:, 0], benches, strict=True):
        brows = [r for r in rows if r["benchmark"] == bench]
        models = _models(brows)
        _draw(ax, models, _cells(brows, "model"))
        ax.set_xticklabels([model_label(m) for m in models], fontsize=TICK_FS, color=INK)
        ax.set_ylabel("Accuracy", fontsize=LABEL_FS, color=MUTED)
        ax.set_title(hop_title(bench), fontsize=SUB_FS, color=INK, pad=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=LEG_FS, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Multi-Hop RxClass Accuracy", fontsize=TITLE_FS, color=INK, y=1.06)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out)


def render(rows: Rows, out_dir: Path) -> None:
    arm_by_model(rows, "acidbase", "Acid–Base Accuracy", out_dir / "fig_arm_comparison_acidbase.png")
    arm_by_model(rows, "rxclass", "RxClass Accuracy", out_dir / "fig_arm_comparison_rxclass.png")
    multihop(rows, out_dir / "fig_arm_comparison_multihop.png")
    acid = [r for r in rows if r["benchmark"] == "acidbase"]
    if acid:
        _single_panel(
            acid,
            "suite",
            SUITE_ORDER,
            [SUITE_LABEL[s] for s in SUITE_ORDER],
            "Acid–Base by Representation",
            out_dir / "fig_acidbase_by_modality.png",
            12.5,
        )
    rx = [r for r in rows if r["benchmark"] == "rxclass"]
    if rx:
        _single_panel(
            rx, "group", FAMILY_ORDER, FAMILY_ORDER, "RxClass by Family", out_dir / "fig_rxclass_by_family.png", 12.5
        )
