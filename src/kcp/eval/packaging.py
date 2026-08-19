"""Artifact packaging helpers (B-P1)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from kcp.eval.paths import REPO_ROOT, cartridge_path
from kcp.eval.tables import collect_factorial_records, emit_tables
from kcp.manifest import load_cartridge


def git_sha(repo: Path | None = None) -> str:
    root = Path(repo) if repo else REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def write_dataset_card(cartridge_id: str, out_path: str | Path | None = None) -> Path:
    cart = load_cartridge(cartridge_path(cartridge_id))
    m = cart.manifest
    vocab = m.vocabulary
    prov = m.provenance
    out = Path(out_path) if out_path else REPO_ROOT / "docs" / "datasets" / f"{cartridge_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    class_count = getattr(vocab, "class_count", None) if vocab else None
    key_classes = list(getattr(vocab, "key_classes", None) or []) if vocab else []
    source = getattr(prov, "source", None) if prov else None
    license_ = getattr(prov, "license", None) if prov else None
    # Extra fields may live on model_extra / dict dump.
    attribution = None
    if prov is not None:
        dump = prov.model_dump() if hasattr(prov, "model_dump") else {}
        attribution = dump.get("attribution")
    lines = [
        f"# Dataset card: {cartridge_id}",
        "",
        f"- **Name:** {m.name}",
        f"- **Domain:** {m.domain}",
        f"- **Version:** {m.version}",
        f"- **Class count:** {class_count if class_count is not None else 'n/a'}",
        f"- **Source:** {source or 'n/a'}",
        f"- **License:** {license_ or 'n/a'}",
        f"- **Attribution:** {attribution or 'n/a'}",
        "",
        "## Description",
        "",
        m.description or "(none)",
        "",
        "## Key classes",
        "",
    ]
    for kc in key_classes:
        lines.append(f"- `{kc}`")
    if not key_classes:
        lines.append("- (none listed)")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def write_results_md(run_dir: str | Path, out_path: str | Path | None = None) -> Path:
    run = Path(run_dir)
    out = Path(out_path) if out_path else run / "RESULTS.md"
    tables_dir = emit_tables(run)
    fac = collect_factorial_records(run)
    n_fac = len(fac)
    correct = sum(1 for r in fac if r.get("correct"))
    acc = (correct / n_fac) if n_fac else None

    figure_paths: list[str] = []
    for pattern in (
        "**/heatmap*.png",
        "**/cost_accuracy_vs_tokens.png",
        "**/reasonbench_latency.png",
        "**/cq_pass_rate.png",
        "**/f1.png",
    ):
        for p in sorted(run.glob(pattern)):
            try:
                figure_paths.append(str(p.relative_to(run)))
            except ValueError:
                figure_paths.append(str(p))

    meta: dict[str, Any] = {}
    meta_path = run / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        tables_rel = str(tables_dir.relative_to(run))
    except ValueError:
        tables_rel = str(tables_dir)

    lines = [
        f"# Results: {run.name}",
        "",
        f"- **Git SHA:** `{git_sha()}`",
        f"- **Run dir:** `{run}`",
        f"- **Factorial n:** {n_fac}",
        f"- **Factorial accuracy:** {acc if acc is not None else 'n/a'}",
        f"- **Tables:** `{tables_rel}`",
        "",
        "## Meta",
        "",
        "```json",
        json.dumps(meta, indent=2, default=str)[:4000],
        "```",
        "",
        "## Figures",
        "",
    ]
    if figure_paths:
        for fp in figure_paths:
            lines.append(f"- `{fp}`")
    else:
        lines.append("- (none found)")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
