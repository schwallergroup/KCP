"""``kcp-bench``: run, grade and plot the paper benchmark.

kcp-bench run [--smoke] [--dry-run]   # query models (needs KCP_API_KEY)
kcp-bench grade                       # raw records -> CSVs (offline)
kcp-bench figures                     # CSVs -> figures (offline)
kcp-bench reproduce                   # grade + figures
kcp-bench traces [...]                # trace & reasoning analysis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kcp.bench.config import ARMS, BENCHMARKS, FIGURES_ROOT, FRONTIER_ROOT, MODEL_ORDER, RAW_ROOT
from kcp.paths import RESULTS_ROOT


def _csv_list(text: str) -> list[str]:
    return [x for x in text.split(",") if x]


def cmd_run(args: argparse.Namespace) -> int:
    from kcp.bench.run import build_messages, build_queue, dispatcher, run_queue
    from kcp.bench.tasks import load_all_tasks
    from kcp.eval.backbone import load_env

    runs = [int(r) for r in _csv_list(args.runs)]
    limit = args.limit
    if args.smoke:
        limit, runs = limit or 2, [0]
    queue = build_queue(
        load_all_tasks(),
        args.out,
        benchmarks=_csv_list(args.benchmarks),
        arms=_csv_list(args.arms),
        models=_csv_list(args.models),
        runs=runs,
        limit=limit,
    )
    print(f"pending units: {len(queue)} -> {args.out}")
    if args.dry_run:
        seen: set[tuple[str, str]] = set()
        for unit in queue:
            if (unit.benchmark, unit.arm) in seen:
                continue
            seen.add((unit.benchmark, unit.arm))
            if unit.arm == "cartridge":
                tools = [t["function"]["name"] for t in dispatcher(unit.benchmark).openai_tool_schemas()]
                print(f"  {unit.benchmark:13s} cartridge  tools={tools}")
            else:
                messages, retrieved = build_messages(unit)
                print(
                    f"  {unit.benchmark:13s} {unit.arm:9s}  prompt={len(messages[-1]['content'])} chars retrieved={len(retrieved)}"
                )
        return 0
    load_env()
    done, errors = run_queue(queue, args.out, workers=args.workers)
    print(f"done: {done} units, {errors} errors")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    from kcp.bench import frontier, grade

    _, accuracy = grade.grade(args.results, args.raw)
    frontier_rows = frontier.grade(args.results / "frontier_per_item.csv", args.frontier)
    print(f"wrote {args.results / 'per_item.csv'}, accuracy.csv ({len(accuracy)} cells)")
    print(f"wrote {args.results / 'frontier_per_item.csv'} ({len(frontier_rows)} rows)")
    grade.print_summary(accuracy)
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from kcp.bench.figures import analysis, dataset, frontier, namerxn, open_weight
    from kcp.bench.figures.style import read_csv

    rows = read_csv(args.results / "per_item.csv")
    frontier_rows = read_csv(args.results / "frontier_per_item.csv")
    open_weight.render(rows, args.out)
    frontier.render(rows, frontier_rows, args.out)
    analysis.render(rows, args.out)
    dataset.render(args.out)
    namerxn.render(args.out)
    return 0


def cmd_traces(argv: list[str]) -> int:
    from kcp.bench.traces.run_analysis import main

    main(argv)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kcp-bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="query the models (resumable)")
    run.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    run.add_argument("--arms", default=",".join(ARMS))
    run.add_argument("--models", default=",".join(MODEL_ORDER))
    run.add_argument("--runs", default="0,1,2")
    run.add_argument("--limit", type=int, default=None, help="items per benchmark")
    run.add_argument("--workers", type=int, default=5, help="parallel API calls")
    run.add_argument("--smoke", action="store_true", help="2 items per benchmark, run 0 only")
    run.add_argument("--dry-run", action="store_true", help="build prompts and tools, call no API")
    run.add_argument("--out", type=Path, default=RAW_ROOT)
    run.set_defaults(func=cmd_run)

    for name, func, help_ in (
        ("grade", cmd_grade, "grade raw records into CSVs"),
        ("figures", cmd_figures, "render all figures from the CSVs"),
        ("reproduce", None, "grade, then render figures"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--raw", type=Path, default=RAW_ROOT)
        p.add_argument("--frontier", type=Path, default=FRONTIER_ROOT)
        p.add_argument("--results", type=Path, default=RESULTS_ROOT, help="where the CSVs live")
        p.add_argument("--out", type=Path, default=FIGURES_ROOT, help="figure directory")
        p.set_defaults(func=func or (lambda a: cmd_grade(a) or cmd_figures(a)))

    sub.add_parser("traces", help="trace & reasoning analysis (see `kcp-bench traces -h`)", add_help=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["traces"]:
        return cmd_traces(argv[1:])
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
