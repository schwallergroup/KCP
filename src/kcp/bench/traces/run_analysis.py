"""Trace & reasoning analysis of the raw run records (``kcp-bench traces``).

    kcp-bench traces                      # one run file (glm / acidbase / cartridge / run0)
    kcp-bench traces --file <path>        # any run*.jsonl[.gz]
    kcp-bench traces --cross-model        # six-model acid-base panel
    kcp-bench traces --grand-cross-model  # six-model panel, all cartridge benchmarks x runs
    kcp-bench traces --batch              # whole matrix, runs pooled per cell

Reads ``results/raw`` and ``results/per_item.csv``; writes only under
``results/figures/trace_analysis``. Graph figures need the Graphviz ``dot`` binary.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from kcp.bench.traces import behavior, iri_grounding, reasoning, tool_graph, tool_stats
from kcp.bench.traces.load import (
    DEFAULT_FILE,
    MODEL_ORDER,
    OUT_DIR,
    RAW_DIR,
    iter_run_files,
    load_correctness,
    load_traces,
    parse_file_id,
)
from kcp.bench.traces.viz import render_dot


def _title(info: dict, run_note: str = "") -> str:
    bits = [info.get("model", "?"), info.get("benchmark", "?"), info.get("arm", "?")]
    t = " · ".join(bits)
    return f"{t}{run_note}"


# --- self checks ------------------------------------------------------------


def self_check(traces, expect_n: int | None = None) -> bool:
    ok = True
    issues = []
    # n_steps field vs realized trace length
    mism = sum(1 for t in traces if int(t.rec.get("n_steps", len(t.steps)) or 0) != len(t.steps))
    if mism:
        issues.append(f"n_steps != len(tool_trace) for {mism}/{len(traces)} items")
    # flag consistency: used_graph_query <-> graph_query present
    flag_bad = 0
    for t in traces:
        has_gq = any(s.tool == "graph_query" for s in t.steps)
        if bool(t.rec.get("used_graph_query")) != has_gq:
            flag_bad += 1
    if flag_bad:
        issues.append(f"used_graph_query flag disagrees with trace for {flag_bad} items")
    # transition-matrix row-stochasticity
    g = tool_graph.aggregate_graph(traces)
    for src in g.present_states():
        if src == "END":
            continue
        tot = g.out_total(src)
        if tot:
            psum = sum(g.prob(src, d) for d in g.present_states())
            if abs(psum - 1.0) > 1e-6:
                issues.append(f"row {src} P-sum={psum:.6f} (not stochastic)")
                ok = False
    if expect_n is not None and len(traces) != expect_n:
        issues.append(f"record count {len(traces)} != expected {expect_n}")
    for msg in issues:
        print(f"  [self-check] WARN: {msg}")
    if not issues:
        print("  [self-check] all checks passed")
    return ok


# --- single file ------------------------------------------------------------


def analyze_file(
    path: Path, out_dir: Path, correctness: dict, run_note: str = "", stem: str | None = None, verbose: bool = True
) -> dict:
    info = parse_file_id(path)
    stem = stem or f"{info['model']}_{info['benchmark']}_{info['arm']}"
    return analyze_traces(load_traces(path), out_dir, correctness, info, run_note=run_note, stem=stem, verbose=verbose)


def analyze_traces(
    traces,
    out_dir: Path,
    correctness: dict,
    info: dict,
    run_note: str = "",
    stem: str | None = None,
    verbose: bool = True,
) -> dict:
    """Core analysis over an already-loaded set of traces (a single run, or several
    runs pooled). All modules share this one entry point."""
    stem = stem or f"{info['model']}_{info['benchmark']}_{info['arm']}"
    title = _title(info, run_note)
    out_dir.mkdir(parents=True, exist_ok=True)

    # tool transition graph (agentic arms only; empty traces => trivial START->END)
    g = tool_graph.aggregate_graph(traces, title)
    if g.n_agentic:
        tool_graph.render_all(g, out_dir, stem, title)

    # tool stats
    st = tool_stats.compute(traces)
    if g.n_agentic:
        tool_stats.make_figure(st, out_dir / f"{stem}_toolstats.png", title)
    tool_stats.write_csv(st, out_dir / f"{stem}_toolstats.csv")

    # iri grounding
    gs = iri_grounding.compute(traces)
    iri_grounding.make_figure(gs, out_dir / f"{stem}_iri_grounding.png", title)
    iri_grounding.write_csv(gs, out_dir / f"{stem}_iri_grounding.csv")

    # reasoning moves
    rr = reasoning.compute(traces)
    reasoning.render_all(rr, out_dir, stem, title)

    # behavior vs correctness
    reasoning_by_key = {(d["item_id"], d["arm"], d["model"], d["run_index"]): d for d in rr.per_item}
    joined = behavior.build_joined(traces, correctness, reasoning_by_key)
    if joined:
        behavior.make_figure(joined, out_dir / f"{stem}_behavior_vs_correctness.png", title)
        behavior.write_csv(joined, out_dir / f"{stem}_behavior.csv")

    if verbose:
        print(
            f"[{title}] traces={len(traces)} agentic={g.n_agentic} "
            f"reasoning_cov={rr.coverage * 100:.0f}% joined={len(joined)}"
        )

    # headline metrics for batch aggregation
    return {
        "benchmark": info["benchmark"],
        "arm": info["arm"],
        "model": info["model"],
        "run": info["run"],
        "n": len(traces),
        "nsteps_mean": statistics.fmean([len(t.steps) for t in traces]) if traces else 0,
        "error_rate": st.total_errored_calls / st.total_calls if st.total_calls else 0,
        "invalid_frac": st.n_with_invalid / len(traces) if traces else 0,
        "reasoning_cov": rr.coverage,
        "mean_backtracks": statistics.fmean(rr.backtracks) if rr.backtracks else 0,
        "faithfulness": statistics.fmean(gs.faithfulness) if gs.faithfulness else 0,
        "strict_acc": (statistics.fmean([1 if r["strict"] else 0 for r in joined]) if joined else None),
    }


def run_single(file: Path, out_dir: Path):
    correctness = load_correctness()
    info = parse_file_id(file)
    print(f"Analyzing {file}")
    traces = load_traces(file)
    expect = 200 if info["benchmark"] == "acidbase" else None
    self_check(traces, expect_n=expect)
    stem = f"{info['model']}_{info['benchmark']}_{info['arm']}"
    analyze_file(file, out_dir, correctness, run_note=f" ({info['run']})", stem=stem)
    _reasoning_spotcheck(traces)
    print(f"Outputs written to {out_dir}")


def _reasoning_spotcheck(traces, k: int = 4):
    """Print a few tagged BACKTRACK segments so a human can eyeball the tagger."""
    shown = 0
    print("\n  [reasoning spot-check] sample self-correction (BACKTRACK) segments:")
    for tr in traces:
        if not tr.has_reasoning:
            continue
        for seg in reasoning.segment(tr.reasoning_content):
            if reasoning.tag_segment(seg) == "BACKTRACK":
                print(f"    - {tr.item_id}: {seg[:110]!r}")
                shown += 1
                break
        if shown >= k:
            break


# --- cross-model panel ------------------------------------------------------


def _compose_panel(model_pngs: list[tuple[str, Path]], out: Path, suptitle: str):
    """Stack the per-model transition-graph PNGs vertically at NATIVE scale.

    Each graph is rendered at the same DPI with the same node font, so a node is
    the same pixel size in every graph. Pasting at native scale (not fitting to
    equal cells) keeps node text uniform across models — wide graphs just take
    more horizontal space. Model titles are baked into each graph (Graphviz
    label), so no per-image caption is added here.
    """
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    if not model_pngs:
        print("No cross-model inputs found.")
        return
    imgs = [Image.open(png).convert("RGB") for _label, png in model_pngs]
    pad = 55
    canvas_w = max(im.width for im in imgs) + 2 * pad
    try:
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 64)
    except Exception:  # pragma: no cover
        font = ImageFont.load_default()
    title_h = 150
    total_h = title_h + sum(im.height for im in imgs) + pad * len(imgs)
    canvas = Image.new("RGB", (canvas_w, total_h), "white")
    ImageDraw.Draw(canvas).text((canvas_w // 2, pad), suptitle, fill=(11, 11, 11), anchor="ma", font=font)
    y = title_h
    for im in imgs:
        canvas.paste(im, ((canvas_w - im.width) // 2, y))
        y += im.height + pad
    canvas.save(out, dpi=(200, 200))
    print(f"Wrote {out}")


def _model_panel_from_paths(
    out_dir: Path, model_to_paths: dict[str, list[Path]], suptitle: str, out_name: str, edges_csv: str | None = None
):
    """Pool each model's run files, render its transition graph, compose the panel.

    Also (optionally) writes a tidy edges CSV aggregating every model's pooled graph.
    """
    parts_dir = out_dir / "_crossmodel_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_base = Path(out_name).stem  # strip any extension so per-model suffixes stick
    model_pngs: list[tuple[str, Path]] = []
    all_edges_rows: list[list] = []
    for model in MODEL_ORDER:
        paths = model_to_paths.get(model) or []
        if not paths:
            continue
        traces = []
        for p in paths:
            traces.extend(load_traces(p))
        g = tool_graph.aggregate_graph(traces, model)
        # prune rare edges harder so pooled graphs stay compact and node text large
        # (restored reconnection edges still keep orphaned nodes attached).
        # Bake the model title into the graph so the native-scale stack needs no caption.
        dot = tool_graph.graph_to_dot(g, model, min_prob=0.08, top_k=3)
        written = render_dot(dot, parts_dir / f"{part_base}_{model}")
        png = next((p for p in written if p.suffix == ".png"), None)
        if png:
            model_pngs.append((f"{model}  (n={g.n_traces})", png))
        for (src, dst), c in sorted(g.edges.items(), key=lambda kv: (kv[0][0], -kv[1])):
            all_edges_rows.append([model, src, dst, c, f"{g.prob(src, dst):.4f}"])
    _compose_panel(model_pngs, out_dir / out_name, suptitle)
    if edges_csv and all_edges_rows:
        import csv

        with open(out_dir / edges_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "src", "dst", "count", "prob_given_src"])
            w.writerows(all_edges_rows)
        print(f"Wrote {out_dir / edges_csv}")


def run_cross_model(out_dir: Path, benchmark: str = "acidbase", arm: str = "cartridge", run: int = 0):
    """Original single-benchmark, single-run panel (kept for reference/regeneration)."""
    model_to_paths = {}
    for model in MODEL_ORDER:
        p = RAW_DIR / benchmark / arm / model / f"run{run}.jsonl"
        if p.exists():
            model_to_paths[model] = [p]
    _model_panel_from_paths(
        out_dir,
        model_to_paths,
        suptitle=f"Tool-transition graphs — {benchmark} · {arm} (run{run})",
        out_name=f"crossmodel_{benchmark}_{arm}_transitions.png",
    )


def run_grand_cross_model(out_dir: Path, arm: str = "cartridge"):
    """Pool every run of every benchmark (per model) into one 6-model panel."""
    model_to_paths: dict[str, list[Path]] = {m: [] for m in MODEL_ORDER}
    n_benchmarks = set()
    for bench, _arm, model, _run, path in iter_run_files(arms=[arm]):
        model_to_paths[model].append(path)
        n_benchmarks.add(bench)
    nb = len(n_benchmarks)
    _model_panel_from_paths(
        out_dir,
        model_to_paths,
        suptitle=(f"Tool-transition graphs — {arm}, all benchmarks pooled ({nb} benchmarks × 3 runs)"),
        out_name=f"crossmodel_ALL_{arm}_transitions.png",
        edges_csv=f"crossmodel_ALL_{arm}_edges.csv",
    )


# --- batch ------------------------------------------------------------------


def run_batch(out_dir: Path, benchmarks=None, arms=None, models=None):
    import csv

    correctness = load_correctness()
    # group run files by cell (benchmark, arm, model)
    cells: dict[tuple[str, str, str], list] = {}
    for bench, arm, model, run, path in iter_run_files(benchmarks, arms, models):
        cells.setdefault((bench, arm, model), []).append((run, path))

    master_rows = []
    for (bench, arm, model), runs in cells.items():
        cell_dir = out_dir / bench / arm / model
        cell_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{model}_{bench}_{arm}"
        # per-run metrics for mean/SD, plus pooled traces for the figures
        per_run = []
        pooled = []
        for run, path in sorted(runs):
            traces = load_traces(path)
            pooled.extend(traces)
            per_run.append(
                analyze_file(path, cell_dir / f"run{run}", correctness, run_note=f" (run{run})", verbose=False)
            )
        # pooled figures (canonical for the cell) over all runs' traces
        info = {"benchmark": bench, "arm": arm, "model": model, "run": "pooled"}
        analyze_traces(pooled, cell_dir, correctness, info, run_note=" (pooled)", stem=stem, verbose=False)

        # aggregate across runs with mean/SD
        def agg(field):
            vals = [r[field] for r in per_run if r[field] is not None]  # noqa: B023 - used within the iteration
            if not vals:
                return ("", "")
            mean = statistics.fmean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return (f"{mean:.4f}", f"{sd:.4f}")

        row = {"benchmark": bench, "arm": arm, "model": model, "n_runs": len(per_run)}
        for f in (
            "nsteps_mean",
            "error_rate",
            "invalid_frac",
            "reasoning_cov",
            "mean_backtracks",
            "faithfulness",
            "strict_acc",
        ):
            row[f"{f}_mean"], row[f"{f}_sd"] = agg(f)
        master_rows.append(row)
        print(f"[batch] {bench}/{arm}/{model}: {len(runs)} runs pooled")

    if master_rows:
        cols = ["benchmark", "arm", "model", "n_runs"] + [
            f"{f}_{s}"
            for f in (
                "nsteps_mean",
                "error_rate",
                "invalid_frac",
                "reasoning_cov",
                "mean_backtracks",
                "faithfulness",
                "strict_acc",
            )
            for s in ("mean", "sd")
        ]
        with open(out_dir / "batch_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(master_rows)
        print(f"[batch] wrote {out_dir / 'batch_summary.csv'} ({len(master_rows)} cells)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, default=DEFAULT_FILE, help="raw run*.jsonl to analyze")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output directory")
    ap.add_argument("--cross-model", action="store_true", help="render 6-model acidbase run0 panel")
    ap.add_argument(
        "--grand-cross-model",
        action="store_true",
        help="render 6-model panel pooling all cartridge benchmarks × 3 runs",
    )
    ap.add_argument("--arm", default="cartridge", help="arm for cross-model panels")
    ap.add_argument("--batch", action="store_true", help="analyze the whole matrix, pooled")
    ap.add_argument("--benchmarks", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.batch:
        run_batch(args.out, args.benchmarks, args.arms, args.models)
    elif args.grand_cross_model:
        run_grand_cross_model(args.out, arm=args.arm)
    elif args.cross_model:
        run_cross_model(args.out)
    else:
        if not args.file.exists():
            sys.exit(f"file not found: {args.file}")
        run_single(args.file, args.out)


if __name__ == "__main__":
    main()
