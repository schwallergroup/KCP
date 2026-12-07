"""Shared house style for every paper figure: palette, sizes, axes, Wilson CIs."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kcp.bench.config import MODELS  # noqa: E402

INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e3e3df"
ERR_INK = "#222222"

# Publication font / mark sizes.
TITLE_FS = 23
SUB_FS = 20
LABEL_FS = 20
TICK_FS = 17
VAL_FS = 16
LEG_FS = 19
ERR_LW = 2.4
CAP_SIZE = 7
CAP_THICK = 2.4

PLASMA = matplotlib.colormaps["plasma"]


def plasma_at(positions: list[float]) -> list[tuple[float, float, float, float]]:
    """Sample plasma at explicit positions (kept away from the pale-yellow end)."""
    return [PLASMA(p) for p in positions]


# Colour follows the entity, never its rank.
ARM_LABEL = {"one_shot": "Closed Book", "rag": "RAG", "cartridge": "Cartridge"}
ARM_ORDER = ("Closed Book", "RAG", "Cartridge")
ARM_COLORS = dict(zip(ARM_ORDER, plasma_at([0.12, 0.48, 0.80]), strict=True))

BENCH_LABEL = {
    "acidbase": "Acid–Base",
    "rxclass": "RxClass 1-hop",
    "rxclass_2hop": "RxClass 2-hop",
    "rxclass_3hop": "RxClass 3-hop",
}
SUITE_ORDER = ("acidbase_ii", "acidbase_si", "acidbase_is", "acidbase_ss")
SUITE_LABEL = {
    "acidbase_ii": "IUPAC→IUPAC",
    "acidbase_si": "SMILES→IUPAC",
    "acidbase_is": "IUPAC→SMILES",
    "acidbase_ss": "SMILES→SMILES",
}
FAMILY_ORDER = ("f1", "f2", "f3", "f4")


def model_label(short: str) -> str:
    """Axis label: short name over parameter count."""
    m = MODELS.get(short)
    return f"{short}\n{m.size}" if m else short


def hop_title(benchmark: str) -> str:
    return benchmark.replace("rxclass_", "RxClass ").replace("hop", "-hop")


def truthy(v: Any) -> bool:
    return v in (True, "True", "true", 1, "1")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def wilson_bar(k: int, n: int) -> tuple[float, float, float]:
    """(p, lower error, upper error) for an error-bar call."""
    p = k / n if n else 0.0
    lo, hi = wilson(k, n)
    return p, max(0.0, p - lo), max(0.0, hi - p)


def mean_over_runs(items: list[dict[str, Any]], metric: str = "strict") -> tuple[float, float, int]:
    """Per-run accuracy, then (mean, sample SD, items per run) across runs."""
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in items:
        by_run[r["run_index"]].append(r)
    per_run = [sum(truthy(i[metric]) for i in v) / len(v) for v in by_run.values() if v]
    if not per_run:
        return 0.0, 0.0, 0
    sd = statistics.stdev(per_run) if len(per_run) > 1 else 0.0
    return statistics.fmean(per_run), sd, max(len(v) for v in by_run.values())


def style_axis(ax, ymax: float = 1.0) -> None:
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.xaxis.grid(False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_ylim(0, ymax)
    ax.set_yticks([i / 5 for i in range(6)])  # 0.0 .. 1.0 regardless of headroom


def bar_with_ci(ax, x: float, p: float, elo: float, ehi: float, width: float, color, label=None) -> None:
    """One bar with a Wilson error bar and its value printed above."""
    ax.bar(
        x,
        p,
        width,
        color=color,
        label=label,
        yerr=[[elo], [ehi]],
        capsize=CAP_SIZE,
        error_kw={"lw": ERR_LW, "capthick": CAP_THICK, "ecolor": ERR_INK},
    )
    ax.text(x, p + ehi + 0.025, f"{p:.2f}", ha="center", va="bottom", fontsize=VAL_FS, color=INK)


def finish_axis(ax, n_groups: int, ymax: float = 1.16) -> None:
    style_axis(ax, ymax=ymax)
    ax.tick_params(axis="both", labelsize=TICK_FS, length=0)
    ax.set_xticks(range(n_groups))


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
