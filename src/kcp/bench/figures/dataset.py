"""Composition of the evaluation set (counts read from the task files)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from kcp.bench.config import BENCHMARKS
from kcp.bench.figures.style import BENCH_LABEL, INK, MUTED, SUITE_LABEL, SUITE_ORDER, plasma_at, plt, save
from kcp.bench.tasks import Task, load_all_tasks

ACID, BASE, YES, NO, CHOICE, SET = plasma_at([0.30, 0.80, 0.72, 0.32, 0.55, 0.08])
# A four-panel overview: smaller type than the single-panel accuracy figures.
TITLE_FS, SUB_FS, LABEL_FS, TICK_FS, VAL_FS = 18, 14, 12, 12, 11
FAMILY_LABEL = {"f1": "f1  groups", "f2": "f2  mechanism", "f3": "f3  taxonomy", "f4": "f4  choice"}


def _answer_form(task: Task) -> str:
    family = str(task.get("family", ""))
    if family.endswith(("-yes", "bool-pos")):
        return "Yes"
    if family.endswith(("-no", "bool-neg")):
        return "No"
    if family == "f1":
        return "Functional-group set"
    return "Forced choice"


def _stacked(ax, groups, ticklabels, stacks: dict[str, tuple[list[int], object]], ymax: float) -> None:
    """Stacked bars (one stack per entry of ``stacks``) with the total printed on top."""
    bottoms = [0] * len(groups)
    for label, (counts, color) in stacks.items():
        ax.bar(range(len(groups)), counts, 0.68, bottom=bottoms, color=color, label=label or None)
        bottoms = [b + c for b, c in zip(bottoms, counts, strict=True)]
    for x, total in enumerate(bottoms):
        ax.text(x, total + ymax * 0.015, str(total), ha="center", va="bottom", fontsize=VAL_FS, color=INK)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e3e3df", lw=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=TICK_FS)
    ax.tick_params(axis="x", labelsize=TICK_FS - 1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(ticklabels, color=INK)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Questions", fontsize=LABEL_FS, color=MUTED)


def render(out_dir: Path) -> None:
    tasks = list(load_all_tasks().values())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))

    per_bench = Counter(t["_benchmark"] for t in tasks)
    ax = axes[0, 0]
    _stacked(
        ax,
        BENCHMARKS,
        [BENCH_LABEL[b].replace(" ", "\n", 1) for b in BENCHMARKS],
        {"": ([per_bench[b] for b in BENCHMARKS], plasma_at([0.15, 0.42, 0.65, 0.85]))},
        270,
    )
    ax.set_yticks(range(0, 201, 50))
    ax.set_title("Questions by benchmark", fontsize=SUB_FS, color=INK)

    acid = [t for t in tasks if t["_benchmark"] == "acidbase"]
    direction = Counter((t["_suite"], "acid" in t["question"].split(" of ")[0]) for t in acid)
    ax = axes[0, 1]
    _stacked(
        ax,
        SUITE_ORDER,
        [SUITE_LABEL[s] for s in SUITE_ORDER],
        {
            "Conjugate acid": ([direction[(s, True)] for s in SUITE_ORDER], ACID),
            "Conjugate base": ([direction[(s, False)] for s in SUITE_ORDER], BASE),
        },
        75,
    )
    ax.set_yticks(range(0, 51, 10))
    ax.tick_params(axis="x", labelsize=TICK_FS - 3)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=TICK_FS)
    ax.set_title("Acid–base by representation", fontsize=SUB_FS, color=INK)

    forms = {"Functional-group set": SET, "Yes": YES, "No": NO, "Forced choice": CHOICE}
    rx = Counter((t["_group"], _answer_form(t)) for t in tasks if t["_benchmark"] == "rxclass")
    families = tuple(FAMILY_LABEL)
    ax = axes[1, 0]
    _stacked(
        ax,
        families,
        [FAMILY_LABEL[f] for f in families],
        {form: ([rx[(f, form)] for f in families], color) for form, color in forms.items()},
        32,
    )
    ax.set_title("RxClass 1-hop by family", fontsize=SUB_FS, color=INK)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=TICK_FS,
        bbox_to_anchor=(0.27, -0.07),
    )

    hops = ("rxclass_2hop", "rxclass_3hop")
    mh = Counter((t["_benchmark"], _answer_form(t)) for t in tasks if t["_benchmark"] in hops)
    ax = axes[1, 1]
    _stacked(
        ax,
        hops,
        ["2-hop", "3-hop"],
        {form: ([mh[(h, form)] for h in hops], forms[form]) for form in ("Yes", "No", "Forced choice")},
        120,
    )
    ax.set_yticks(range(0, 81, 20))
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=TICK_FS)
    ax.set_title("Multi-hop by answer form", fontsize=SUB_FS, color=INK)

    fig.suptitle(f"Evaluation dataset  ·  {len(tasks)} questions", fontsize=TITLE_FS, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save(fig, out_dir / "fig_dataset_statistics.png")
