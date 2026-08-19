"""Incremental figure generation for eval runs (Agg backend, atomic writes)."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

# Headless plotting for servers / CI.
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def atomic_save(fig: Any, path: Path) -> None:
    """Write PNG via temp file then rename so viewers never see truncated files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep a real image suffix so matplotlib can infer the format.
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    fig.savefig(tmp, dpi=120, bbox_inches="tight")
    plt.close(fig)
    tmp.replace(path)


def refresh_cq_pass_rate(records: list[dict[str, Any]], out_dir: Path) -> Path:
    """Bar chart of CQ pass rate by cartridge."""
    by_cart: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_cart[str(r.get("domain") or r.get("cartridge") or "?")].append(
            bool(r.get("correct") or r.get("passed"))
        )
    labels = sorted(by_cart)
    rates = [
        (sum(by_cart[k]) / len(by_cart[k]) if by_cart[k] else 0.0) for k in labels
    ]
    counts = [len(by_cart[k]) for k in labels]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, rates, color="#2a6f97")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pass rate")
    ax.set_title("CQ regression pass rate")
    for bar, n, rate in zip(bars, counts, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{rate:.0%} (n={n})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    out = Path(out_dir) / "cq_pass_rate.png"
    atomic_save(fig, out)
    return out


def refresh_replay_status(records: list[dict[str, Any]], out_dir: Path) -> Path:
    """Pass/fail bars for transcript replays."""
    labels = [str(r.get("task_id") or r.get("id") or "?") for r in records]
    passed = [1 if (r.get("correct") or r.get("passed")) else 0 for r in records]
    colors = ["#2a9d8f" if p else "#e76f51" for p in passed]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(labels, passed, color=colors)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Passed")
    ax.set_title("Transcript replay status")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["fail", "pass"])
    out = Path(out_dir) / "replay_status.png"
    atomic_save(fig, out)
    return out


def refresh_factorial_heatmap(
    records: list[dict[str, Any]], out_dir: Path, *, title: str = "Task accuracy"
) -> Path:
    """Heatmap of accuracy: access_mode × domain (optionally one model)."""
    modes: list[str] = []
    domains: list[str] = []
    buckets: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in records:
        mode = str(r.get("access_mode") or "")
        domain = str(r.get("domain") or "")
        if not mode or not domain:
            continue
        if mode not in modes:
            modes.append(mode)
        if domain not in domains:
            domains.append(domain)
        buckets[(mode, domain)].append(bool(r.get("correct")))

    out = Path(out_dir) / "accuracy_heatmap.png"
    if not modes or not domains:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "no factorial data yet", ha="center", va="center")
        ax.axis("off")
        atomic_save(fig, out)
        return out

    mat: list[list[float | None]] = [
        [None for _ in domains] for _ in modes
    ]
    for i, mode in enumerate(modes):
        for j, domain in enumerate(domains):
            vals = buckets.get((mode, domain)) or []
            if vals:
                mat[i][j] = sum(vals) / len(vals)

    # Replace None with nan-equivalent for imshow via masked list of floats.
    plot_mat = [
        [(-1.0 if v is None else float(v)) for v in row] for row in mat
    ]
    fig, ax = plt.subplots(
        figsize=(max(5, 1.4 * len(domains) + 2), max(4, 0.45 * len(modes) + 2))
    )
    cmap = plt.cm.YlGn.copy()
    cmap.set_under("#eeeeee")
    im = ax.imshow(plot_mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels(domains, rotation=20, ha="right")
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels(modes)
    ax.set_title(title)
    for i in range(len(modes)):
        for j in range(len(domains)):
            v = mat[i][j]
            if v is not None:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    atomic_save(fig, out)
    return out


def _model_metrics(
    rows: list[dict[str, Any]],
) -> tuple[float, float, float]:
    if not rows:
        return 0.0, 0.0, 0.0
    acc = sum(1 for r in rows if r.get("correct")) / len(rows)
    prov = sum(1 for r in rows if r.get("grounded")) / len(rows)
    bad = sum(
        int(r.get("claimed_without_iri") or 0) + (0 if r.get("grounded") else 1)
        for r in rows
    )
    grounded = max(0.0, 1.0 - bad / (len(rows) * 2))
    return acc, prov, grounded


def refresh_factorial_by_model(
    records: list[dict[str, Any]], out_dir: Path
) -> Path:
    """Grouped bars: accuracy / provenance / groundedness by model."""
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        model = str(r.get("model") or (r.get("extra") or {}).get("model") or "unknown")
        by_model[model].append(r)

    models = sorted(by_model)
    out = Path(out_dir) / "factorial_by_model.png"
    combined = Path(out_dir) / "combined_by_model.png"

    def _draw(path: Path) -> None:
        if not models:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "no model data yet", ha="center", va="center")
            ax.axis("off")
            atomic_save(fig, path)
            return
        short = [m.split("/")[-1][:28] for m in models]
        acc, prov, grounded = [], [], []
        for m in models:
            a, p, g = _model_metrics(by_model[m])
            acc.append(a)
            prov.append(p)
            grounded.append(g)
        x = list(range(len(models)))
        width = 0.25
        fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(models)), 4.5))
        ax.bar([i - width for i in x], acc, width, label="accuracy", color="#264653")
        ax.bar(x, prov, width, label="provenance", color="#2a9d8f")
        ax.bar(
            [i + width for i in x],
            grounded,
            width,
            label="groundedness",
            color="#e9c46a",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Rate")
        ax.set_title("Factorial outcomes by model")
        ax.legend(loc="upper right")
        atomic_save(fig, path)

    _draw(out)
    _draw(combined)
    return out


def refresh_annotation_f1(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    filename: str = "annotation_f1.png",
) -> Path:
    """Grouped P/R/F1 by model × access_mode."""
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )
    for r in records:
        model = str(r.get("model") or "unknown")
        mode = str(r.get("access_mode") or "?")
        key = (model, mode)
        extra = r.get("extra") or {}
        counts[key]["tp"] += int(extra.get("tp") or 0)
        counts[key]["fp"] += int(extra.get("fp") or 0)
        counts[key]["fn"] += int(extra.get("fn") or 0)

    keys = sorted(counts)
    out = Path(out_dir) / filename
    if not keys:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "no annotation data yet", ha="center", va="center")
        ax.axis("off")
        atomic_save(fig, out)
        return out

    labels = [f"{m.split('/')[-1][:18]}\n{mode}" for m, mode in keys]
    prec, rec, f1 = [], [], []
    for key in keys:
        tp, fp, fn = counts[key]["tp"], counts[key]["fp"], counts[key]["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r_ = tp / (tp + fn) if (tp + fn) else 0.0
        f = (2 * p * r_ / (p + r_)) if (p + r_) else 0.0
        prec.append(p)
        rec.append(r_)
        f1.append(f)

    x = list(range(len(keys)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(keys)), 4.5))
    ax.bar([i - width for i in x], prec, width, label="precision", color="#264653")
    ax.bar(x, rec, width, label="recall", color="#2a9d8f")
    ax.bar([i + width for i in x], f1, width, label="f1", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Entity annotation (strict ChEBI ID)")
    ax.legend(loc="upper right")
    atomic_save(fig, out)
    return out


def refresh_session_by_step(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    filename: str = "session_by_step.png",
) -> Path:
    """Accuracy by session step index, one line per access mode."""
    by_mode: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        mode = str(r.get("access_mode") or "?")
        step = int((r.get("extra") or {}).get("step_index") or 0)
        by_mode[mode][step].append(bool(r.get("correct")))

    fig, ax = plt.subplots(figsize=(7, 4))
    if not by_mode:
        ax.text(0.5, 0.5, "no session data yet", ha="center", va="center")
        ax.axis("off")
    else:
        for mode, steps in sorted(by_mode.items()):
            xs = sorted(steps)
            ys = [
                (sum(steps[i]) / len(steps[i]) if steps[i] else 0.0) for i in xs
            ]
            ax.plot(xs, ys, marker="o", label=mode)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Step index")
        ax.set_ylabel("Accuracy")
        ax.set_title("Session compounding by step")
        ax.legend(loc="best", fontsize=8)
    out = Path(out_dir) / filename
    atomic_save(fig, out)
    return out


def refresh_reasonbench(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    filename: str = "reasonbench_latency.png",
) -> Path:
    """Bar chart of mean latency by label (positive/negative)."""
    by_label: dict[str, list[float]] = defaultdict(list)
    for r in records:
        extra = r.get("extra") or {}
        label = str(extra.get("label") or r.get("tags", ["?"])[0])
        by_label[label].append(float(extra.get("latency_s") or 0.0))
    fig, ax = plt.subplots(figsize=(6, 4))
    if not by_label:
        ax.text(0.5, 0.5, "no reasonbench data yet", ha="center", va="center")
        ax.axis("off")
    else:
        labels = sorted(by_label)
        means = [
            (sum(by_label[k]) / len(by_label[k]) if by_label[k] else 0.0)
            for k in labels
        ]
        ax.bar(labels, means, color="#264653")
        ax.set_ylabel("Mean latency (s)")
        ax.set_title("Reasonbench latency by label")
    out = Path(out_dir) / filename
    atomic_save(fig, out)
    return out


def refresh_cost_scatter(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    filename: str = "cost_accuracy_vs_tokens.png",
) -> Path:
    """Scatter: accuracy vs mean tokens, one point per (mode × model)."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        model = str(r.get("model") or (r.get("extra") or {}).get("model") or "?")
        mode = str(r.get("access_mode") or "?")
        buckets[(mode, model)].append(r)
    fig, ax = plt.subplots(figsize=(7, 5))
    if not buckets:
        ax.text(0.5, 0.5, "no cost data yet", ha="center", va="center")
        ax.axis("off")
    else:
        for (mode, model), rows in sorted(buckets.items()):
            n = len(rows)
            acc = sum(1 for r in rows if r.get("correct")) / n if n else 0.0
            toks = [
                float(r.get("tokens_in") or 0) + float(r.get("tokens_out") or 0)
                for r in rows
            ]
            mean_tok = (sum(toks) / n) if n else 0.0
            label = f"{mode} / {model.split('/')[-1]}"
            ax.scatter([mean_tok], [acc], s=60, label=label)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Mean tokens (in+out)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy vs mean tokens (mode × model)")
        ax.legend(loc="best", fontsize=7)
    out = Path(out_dir) / filename
    atomic_save(fig, out)
    return out
