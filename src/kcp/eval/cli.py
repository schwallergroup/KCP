"""CLI entry for `kcp-eval`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kcp.eval.annotation import run_annotation_eval
from kcp.eval.backbone import (
    EPFL_REASONING_MODELS,
    OpenAICompatBackbone,
    EpflMistralBackbone,
    epfl_settings,
    load_epfl_env,
    model_supports_reasoning,
    write_run_manifest,
)
from kcp.eval.harness import run_cq_regression, run_replay, summarize_cq_results
from kcp.eval.live import run_factorial
from kcp.eval.metrics import new_run_dir, write_run_report
from kcp.eval.paths import EVALS_ROOT, REPO_ROOT
from kcp.eval.report import RunSink, new_figures_run_dir
from kcp.eval.session import run_session_file
from kcp.server import ACCESS_MODE_TOOLS

# Re-export alias so static checkers see the deprecated name as used.
_ = EpflMistralBackbone

LOCAL_MODELS = (
    None,  # resolved to EPFL_MODEL / default Mistral at runtime
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "swiss-ai/Apertus-v1.5-70B",
)

# Re-export paper-prep trio for scripts / docs.
_ = EPFL_REASONING_MODELS

CQ_CARTRIDGES = ("mini-test", "textbook-chem", "chebi-mini")
REPLAY_TRANSCRIPTS = ("aspirin-smiles-replay", "solvent-subsumption-replay")
SESSION_FILES = (
    ("biomed-compounding", "chebi-mini", "biomed"),
    ("textbook-compounding", "textbook-chem", "textbook"),
)


def _fake_embedder():
    def _embed(text: str) -> list[float]:
        h = abs(hash(text)) % (10**9)
        return [((h >> i) & 255) / 255.0 for i in range(0, 32, 8)]

    return _embed


def _resolve_models(models: list[str] | None) -> list[str]:
    load_epfl_env()
    default = epfl_settings()["model"]
    if models:
        return list(models)
    out: list[str] = []
    for m in LOCAL_MODELS:
        out.append(default if m is None else m)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    uniq: list[str] = []
    for m in out:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def cmd_cq(args: argparse.Namespace) -> int:
    results = run_cq_regression(
        args.cartridge,
        embedder=_fake_embedder(),
        clock=lambda: "2026-08-05T12:00:00Z",
    )
    summary = summarize_cq_results(results)
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


def cmd_replay(args: argparse.Namespace) -> int:
    result = run_replay(
        args.transcript,
        embedder=_fake_embedder(),
    )
    print(json.dumps({"id": result.id, "passed": result.passed, "failures": result.failures}, indent=2))
    return 0 if result.passed else 1


def cmd_factorial(args: argparse.Namespace) -> int:
    load_epfl_env()
    model = args.model or epfl_settings()["model"]
    backbone = OpenAICompatBackbone(model=model)
    modes = (
        tuple(args.access_mode)
        if args.access_mode
        else tuple(ACCESS_MODE_TOOLS.keys())
    )
    policies = tuple(args.policy) if args.policy else ("direct", "cot")
    out = Path(args.out) if args.out else new_run_dir(EVALS_ROOT / "runs")
    write_run_manifest(
        out,
        models=[model],
        temperature=backbone.temperature,
        max_tokens=backbone.max_tokens,
        policies=policies,
        reasoning_levels=("off", "on")
        if "gpt-oss" in model or "Qwen" in model
        else ("off",),
        access_modes=modes,
    )
    sink: RunSink | None = None
    if args.incremental or str(out).find("figures") >= 0:
        sink = RunSink(
            out,
            meta={
                "model": model,
                "policies": list(policies),
                "access_modes": list(modes),
                "repo": str(REPO_ROOT),
                "metrics_version": 2,
            },
        )

    def _on_record(rec):
        if sink is not None:
            sink.record("factorial", rec, model=model)
            print(
                f"[factorial] {model} {rec.access_mode}/{rec.domain}/"
                f"{rec.backbone_policy} {rec.task_id} correct={rec.correct}",
                flush=True,
            )

    from kcp.eval.live import parse_domains_arg

    domains = parse_domains_arg(args.domain)
    tasks_by_domain = None
    if args.benchmark:
        from kcp.eval.benchmarks import BenchmarkMissingError, load_benchmark_tasks

        try:
            bench_tasks = load_benchmark_tasks(
                args.benchmark, limit=args.limit, seed=0
            )
        except BenchmarkMissingError as exc:
            print(json.dumps({"ok": False, "error": "benchmark_missing", "detail": str(exc)}))
            return 2
        cart = args.benchmark_cartridge or "mini-test"
        domains = [(args.benchmark, cart)]
        tasks_by_domain = {args.benchmark: bench_tasks}

    records = run_factorial(
        backbone=backbone,
        domains=domains,
        access_modes=modes,
        policies=policies,
        task_limit=None if args.benchmark else args.limit,
        embedder=_fake_embedder(),
        clock=lambda: "2026-08-05T12:00:00Z",
        max_steps=args.max_steps,
        model=model,
        on_record=_on_record if sink is not None else None,
        tasks_by_domain=tasks_by_domain,
    )
    if sink is None:
        write_run_report(
            records,
            out,
            meta={
                "model": model,
                "policies": list(policies),
                "access_modes": list(modes),
                "repo": str(REPO_ROOT),
            },
        )
    print(f"wrote {out} ({len(records)} records)")
    return 0


def cmd_reasonbench(args: argparse.Namespace) -> int:
    from kcp.eval.reasonbench import run_reasonbench, summary_to_records

    summary = run_reasonbench(
        args.cartridge,
        n_positive=args.n_positive,
        n_negative=args.n_negative,
        seed=args.seed,
    )
    out = Path(args.out) if args.out else new_run_dir(EVALS_ROOT / "runs")
    sink = RunSink(
        out,
        meta={
            "cartridge": args.cartridge,
            "reasoner": summary.reasoner,
            "available_reasoners": summary.available_reasoners,
            "repo": str(REPO_ROOT),
            "metrics_version": 2,
        },
    )
    for row in summary_to_records(summary):
        sink.record("reasonbench", row)
    report = {
        "cartridge_id": summary.cartridge_id,
        "reasoner": summary.reasoner,
        "available_reasoners": summary.available_reasoners,
        "n": summary.n,
        "n_positive": summary.n_positive,
        "n_negative": summary.n_negative,
        "accuracy": summary.accuracy,
        "precision_on_positives": summary.precision_on_positives,
        "latency_p50_s": summary.latency_p50_s,
        "latency_p95_s": summary.latency_p95_s,
        "materialization_s": summary.materialization_s,
        "out": str(out),
    }
    (out / "reasonbench" / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if summary.n and summary.accuracy >= 0.0 else 1


def cmd_annotate(args: argparse.Namespace) -> int:
    load_epfl_env()
    model = args.model or epfl_settings()["model"]
    backbone = OpenAICompatBackbone(model=model)
    modes = (
        tuple(args.access_mode)
        if args.access_mode
        else ("closed_book", "cartridge_reason")
    )
    out = Path(args.out) if args.out else new_figures_run_dir()
    sink = RunSink(out, meta={"model": model, "kind": "annotation"})

    def _on_record(rec):
        sink.record("annotation", rec, model=model)
        f1 = (rec.extra or {}).get("f1")
        print(
            f"[annotate] {model} {rec.access_mode} {rec.task_id} f1={f1}",
            flush=True,
        )

    records = run_annotation_eval(
        backbone=backbone,
        access_modes=modes,
        doc_limit=args.limit,
        max_steps=args.max_steps,
        embedder=_fake_embedder(),
        clock=lambda: "2026-08-05T12:00:00Z",
        model=model,
        on_record=_on_record,
    )
    print(f"wrote {out} ({len(records)} annotation records)")
    return 0


def cmd_local(args: argparse.Namespace) -> int:
    """Full local Phase 5 suite with incremental figures under figures/."""
    load_epfl_env()
    out = Path(args.out) if args.out else new_figures_run_dir()
    out.mkdir(parents=True, exist_ok=True)
    models = _resolve_models(args.model)
    modes = (
        tuple(args.access_mode)
        if args.access_mode
        else tuple(ACCESS_MODE_TOOLS.keys())
    )
    policies = tuple(args.policy) if args.policy else ("direct", "cot")
    rlevels = tuple(args.reasoning_levels) if getattr(args, "reasoning_levels", None) else ("off", "on")
    resume = bool(args.resume)
    sink = RunSink(
        out,
        meta={
            "models": models,
            "policies": list(policies),
            "access_modes": list(modes),
            "repo": str(REPO_ROOT),
            "phase": "phase_5_local",
            "resume": resume,
            "metrics_version": 2,
        },
        preload=resume,
    )
    write_run_manifest(
        out,
        models=models,
        temperature=0.0,
        max_tokens=2000,
        policies=policies,
        reasoning_levels=rlevels,
        access_modes=modes,
    )
    embedder = _fake_embedder()
    clock = lambda: "2026-08-05T12:00:00Z"
    failed = 0
    fac_skip = sink.factorial_skip_keys() if resume else set()
    ann_skip = sink.annotation_skip_keys() if resume else set()

    print(
        f"[local] writing incrementally to {out}"
        + (f" (resume: skip {len(fac_skip)} factorial, {len(ann_skip)} ann)" if resume else ""),
        flush=True,
    )

    # --- A. CQ regression ---
    cq_cartridges = tuple(getattr(args, "cq_cartridge", None) or CQ_CARTRIDGES)
    if resume and sink.records("cq"):
        print(f"[cq] resume: keeping {len(sink.records('cq'))} existing results", flush=True)
    else:
        for cart in cq_cartridges:
            def _on_cq(result, cartridge=cart):
                sink.record(
                    "cq",
                    {
                        "task_id": result.id,
                        "id": result.id,
                        "domain": cartridge,
                        "cartridge": cartridge,
                        "correct": result.passed,
                        "passed": result.passed,
                        "failures": result.failures,
                        "tags": result.tags,
                    },
                )
                print(
                    f"[cq] {cartridge}/{result.id} passed={result.passed}",
                    flush=True,
                )

            results = run_cq_regression(
                cart, embedder=embedder, clock=clock, on_result=_on_cq
            )
            summary = summarize_cq_results(results)
            if summary["failed"]:
                failed += summary["failed"]
                print(f"[cq] {cart} FAILED {summary['ids_failed']}", flush=True)

    # --- B. Transcript replays ---
    if resume and sink.records("replay"):
        print(
            f"[replay] resume: keeping {len(sink.records('replay'))} existing results",
            flush=True,
        )
    else:
        for tid in REPLAY_TRANSCRIPTS:
            result = run_replay(tid, embedder=embedder)
            sink.record(
                "replay",
                {
                    "task_id": result.id,
                    "id": result.id,
                    "correct": result.passed,
                    "passed": result.passed,
                    "failures": result.failures,
                },
            )
            print(f"[replay] {result.id} passed={result.passed}", flush=True)
            if not result.passed:
                failed += 1

    # --- C. Live factorial (per model) ---
    if not args.skip_live:
        from kcp.eval.live import parse_domains_arg

        domains = parse_domains_arg(getattr(args, "domain", None))
        for model in models:
            print(f"[factorial] model={model}", flush=True)
            backbone = OpenAICompatBackbone(model=model)
            rlevels = (
                tuple(args.reasoning_levels)
                if getattr(args, "reasoning_levels", None)
                else (
                    ("off", "on") if model_supports_reasoning(model) else ("off",)
                )
            )

            def _on_fac(rec, m=model):
                sink.record("factorial", rec, model=m)
                err = f" error={rec.error}" if rec.error else ""
                print(
                    f"[factorial] {m} {rec.access_mode}/{rec.domain}/"
                    f"{rec.backbone_policy} {rec.task_id} correct={rec.correct}{err}",
                    flush=True,
                )

            run_factorial(
                backbone=backbone,
                domains=domains,
                access_modes=modes,
                policies=policies,
                reasoning_levels=rlevels,
                task_limit=args.limit,
                embedder=embedder,
                clock=clock,
                max_steps=args.max_steps,
                model=model,
                on_record=_on_fac,
                skip_keys=fac_skip,
            )

    # --- D. Annotation ---
    if not args.skip_annotate:
        ann_modes = (
            tuple(args.annotate_access_mode)
            if args.annotate_access_mode
            else ("closed_book", "cartridge_reason")
        )
        for model in models:
            print(f"[annotate] model={model}", flush=True)
            backbone = OpenAICompatBackbone(model=model)

            def _on_ann(rec, m=model):
                sink.record("annotation", rec, model=m)
                print(
                    f"[annotate] {m} {rec.access_mode} {rec.task_id} "
                    f"f1={(rec.extra or {}).get('f1')}",
                    flush=True,
                )

            run_annotation_eval(
                backbone=backbone,
                access_modes=ann_modes,
                doc_limit=args.annotate_limit or args.limit,
                max_steps=args.max_steps,
                embedder=embedder,
                clock=clock,
                model=model,
                on_record=_on_ann,
                skip_keys=ann_skip,
            )

    # --- E. Session compounding ---
    if not getattr(args, "skip_session", False) and not args.skip_live:
        sess_skip = sink.session_skip_keys() if resume else set()
        for sess_name, cart_id, domain in SESSION_FILES:
            for model in models:
                print(f"[session] {sess_name} model={model}", flush=True)
                backbone = OpenAICompatBackbone(model=model)

                def _on_sess(rec, m=model):
                    sink.record("session", rec, model=m)
                    print(
                        f"[session] {m} {rec.access_mode} step="
                        f"{(rec.extra or {}).get('step_index')} "
                        f"{rec.task_id} correct={rec.correct}",
                        flush=True,
                    )

                run_session_file(
                    sess_name,
                    backbone=backbone,
                    cartridge_id=cart_id,
                    domain=domain,
                    model=model,
                    embedder=embedder,
                    clock=clock,
                    max_steps=args.max_steps,
                    on_record=_on_sess,
                    skip_keys=sess_skip,
                )

    print(f"[local] done → {out} (cq/replay failures={failed})", flush=True)
    return 0 if failed == 0 else 1


def cmd_session(args: argparse.Namespace) -> int:
    load_epfl_env()
    model = args.model or epfl_settings()["model"]
    backbone = OpenAICompatBackbone(model=model)
    out = Path(args.out) if args.out else new_figures_run_dir()
    sink = RunSink(out, meta={"model": model, "kind": "session", "metrics_version": 2})

    def _on_record(rec):
        sink.record("session", rec, model=model)
        print(
            f"[session] {rec.access_mode} {(rec.extra or {}).get('step_index')} "
            f"{rec.task_id} correct={rec.correct}",
            flush=True,
        )

    records = run_session_file(
        args.name,
        backbone=backbone,
        cartridge_id=args.cartridge,
        domain=args.domain or args.name,
        model=model,
        embedder=_fake_embedder(),
        clock=lambda: "2026-08-05T12:00:00Z",
        max_steps=args.max_steps,
        on_record=_on_record,
    )
    print(f"wrote {out} ({len(records)} session records)")
    return 0


def cmd_rescore(args: argparse.Namespace) -> int:
    """Offline recompute accuracy under the strict scorer (A-E1)."""
    from kcp.eval.scoring import naive_substring_accuracy, rescore_results_jsonl

    path = Path(args.results)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    naive = naive_substring_accuracy(rows)
    out = Path(args.out) if args.out else None
    summary = rescore_results_jsonl(path, out_path=out, kind=args.kind)
    print(
        json.dumps(
            {
                "naive_accuracy": naive,
                "strict_accuracy": summary["overall"]["task_accuracy"],
                "n": summary["n"],
                "overall": summary["overall"],
                "out": str(out) if out else None,
            },
            indent=2,
        )
    )
    return 0


def cmd_draft_tasks(args: argparse.Namespace) -> int:
    from kcp.eval.paths import REPO_ROOT
    from kcp.eval.tasks_tools import (
        draft_rxclass_tasks,
        draft_tasks,
        write_candidates,
        write_rxclass_review_sheet,
    )

    if args.domain == "rxclass" or args.cartridge == "rxclass-core":
        cands = draft_rxclass_tasks(
            cartridge_id=args.cartridge,
            n=args.n,
        )
        path = write_candidates(args.domain, cands)
        sheet = write_rxclass_review_sheet(
            cands,
            REPO_ROOT / "project_notes" / "human_verify" / "rxclass_candidates_review.md",
        )
        print(f"wrote {len(cands)} candidates → {path}")
        print(f"review sheet → {sheet}")
        print("Do NOT promote to tasks.jsonl until gold answers are human-verified.")
        return 0

    cands = draft_tasks(args.cartridge, n=args.n, domain=args.domain)
    path = write_candidates(args.domain, cands)
    print(f"wrote {len(cands)} candidates → {path}")
    print("Do NOT promote to tasks.jsonl until gold answers are human-verified.")
    return 0


def cmd_validate_tasks(args: argparse.Namespace) -> int:
    from kcp.eval.live import load_tasks
    from kcp.eval.paths import cartridge_path, tasks_dir
    from kcp.eval.tasks_tools import validate_task_suite
    from kcp.manifest import load_cartridge
    from kcp.store import KcpStore

    domain_dir = tasks_dir(args.domain)
    task_path = domain_dir / "tasks.jsonl"
    cand_path = domain_dir / "candidates.jsonl"
    if task_path.is_file():
        path = task_path
    elif cand_path.is_file():
        path = cand_path
    else:
        print(json.dumps({"ok": False, "errors": [f"no tasks.jsonl or candidates.jsonl in {domain_dir}"]}))
        return 1
    tasks = load_tasks(path, validate=False)
    store = None
    if args.cartridge:
        store = KcpStore.from_cartridge(load_cartridge(cartridge_path(args.cartridge)))
    fair = bool(args.fair_questions) or args.domain == "rxclass"
    errors = validate_task_suite(tasks, store=store, fair_questions=fair)
    if errors:
        print(json.dumps({"ok": False, "path": str(path), "errors": errors}, indent=2))
        return 1
    print(json.dumps({"ok": True, "n": len(tasks), "path": str(path), "fair_questions": fair}, indent=2))
    return 0


def cmd_tables(args: argparse.Namespace) -> int:
    from kcp.eval.tables import emit_tables

    out = emit_tables(args.run, args.out)
    print(f"wrote tables → {out}")
    return 0


def cmd_results_md(args: argparse.Namespace) -> int:
    from kcp.eval.packaging import write_results_md

    out = write_results_md(args.run, args.out)
    print(f"wrote {out}")
    return 0


def cmd_dataset_card(args: argparse.Namespace) -> int:
    from kcp.eval.packaging import write_dataset_card

    out = write_dataset_card(args.cartridge, out_path=args.out)
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> None:
    from kcp import __version__

    parser = argparse.ArgumentParser(description="KCP evaluation harness")
    parser.add_argument(
        "--version",
        action="version",
        version=f"kcp-eval {__version__}",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cq = sub.add_parser("cq", help="Run CQ regression suite")
    p_cq.add_argument("--cartridge", default="mini-test")
    p_cq.set_defaults(func=cmd_cq)

    p_re = sub.add_parser("replay", help="Replay a recorded transcript")
    p_re.add_argument("--transcript", default="aspirin-smiles-replay")
    p_re.set_defaults(func=cmd_replay)

    p_fac = sub.add_parser("factorial", help="Live A×B×C factorial (calls EPFL)")
    p_fac.add_argument("--model", default=None, help="Override EPFL_MODEL")
    p_fac.add_argument(
        "--access-mode",
        action="append",
        choices=tuple(ACCESS_MODE_TOOLS.keys()),
        help="Restrict access modes (repeatable)",
    )
    p_fac.add_argument(
        "--policy",
        action="append",
        choices=("direct", "cot"),
        help="Restrict backbone policies (repeatable)",
    )
    p_fac.add_argument("--limit", type=int, default=None, help="Max tasks per cell")
    p_fac.add_argument("--max-steps", type=int, default=8)
    p_fac.add_argument("--out", default=None, help="Output run directory")
    p_fac.add_argument(
        "--incremental",
        action="store_true",
        help="Flush JSON+PNG after each task (default when --out under figures/)",
    )
    p_fac.add_argument(
        "--domain",
        action="append",
        help="domain:cartridge_id (repeatable). Default: textbook+biomed(+reactions)",
    )
    p_fac.add_argument(
        "--benchmark",
        default=None,
        help="External benchmark id (fixture-mcq; gated datasets deferred)",
    )
    p_fac.add_argument(
        "--benchmark-cartridge",
        default="mini-test",
        help="Cartridge used when --benchmark is set",
    )
    p_fac.set_defaults(func=cmd_factorial)

    p_ann = sub.add_parser(
        "annotate", help="Entity annotation F1 on filtered EnzChemRED"
    )
    p_ann.add_argument("--model", default=None)
    p_ann.add_argument(
        "--access-mode",
        action="append",
        choices=tuple(ACCESS_MODE_TOOLS.keys()),
    )
    p_ann.add_argument("--limit", type=int, default=None, help="Max documents")
    p_ann.add_argument("--max-steps", type=int, default=8)
    p_ann.add_argument("--out", default=None, help="Output under figures/")
    p_ann.set_defaults(func=cmd_annotate)

    p_local = sub.add_parser(
        "local",
        help="Phase 5 local eval: CQ + replay + factorial + annotate → figures/",
    )
    p_local.add_argument(
        "--model",
        action="append",
        help="Model id (repeatable). Default: the four Phase-5 EPFL models.",
    )
    p_local.add_argument(
        "--access-mode",
        action="append",
        choices=tuple(ACCESS_MODE_TOOLS.keys()),
    )
    p_local.add_argument(
        "--policy",
        action="append",
        choices=("direct", "cot"),
    )
    p_local.add_argument(
        "--reasoning-levels",
        action="append",
        choices=("off", "on"),
        help="Reasoning toggle per factorial cell (default: off+on for capable models)",
    )
    p_local.add_argument(
        "--cq-cartridge",
        action="append",
        help="CQ regression cartridge (repeatable). Default: mini-test, textbook-chem, chebi-mini",
    )
    p_local.add_argument(
        "--annotate-access-mode",
        action="append",
        choices=tuple(ACCESS_MODE_TOOLS.keys()),
    )
    p_local.add_argument("--limit", type=int, default=None, help="Max tasks/docs per cell")
    p_local.add_argument(
        "--domain",
        action="append",
        help="domain:cartridge_id (repeatable). Default: textbook+biomed(+reactions)",
    )
    p_local.add_argument(
        "--annotate-limit",
        type=int,
        default=None,
        help="Max annotation docs (overrides --limit for annotate)",
    )
    p_local.add_argument("--max-steps", type=int, default=8)
    p_local.add_argument("--out", default=None, help="figures/<run> directory")
    p_local.add_argument(
        "--resume",
        action="store_true",
        help="Skip CQ/replay/factorial/annotation items already in --out",
    )
    p_local.add_argument("--skip-live", action="store_true")
    p_local.add_argument("--skip-annotate", action="store_true")
    p_local.add_argument(
        "--skip-session",
        action="store_true",
        help="Skip session compounding eval (A-E3)",
    )
    p_local.set_defaults(func=cmd_local)

    p_rescore = sub.add_parser(
        "rescore",
        help="Offline rescore results.jsonl with the strict scorer",
    )
    p_rescore.add_argument("--results", required=True, help="Path to results.jsonl")
    p_rescore.add_argument("--out", default=None, help="Optional output run directory")
    p_rescore.add_argument(
        "--kind",
        default="factorial",
        choices=("cq", "replay", "factorial", "annotation", "session", "reasonbench"),
    )
    p_rescore.set_defaults(func=cmd_rescore)

    p_sess = sub.add_parser("session", help="Multi-step session compounding eval")
    p_sess.add_argument("--name", default="textbook-compounding")
    p_sess.add_argument("--cartridge", default="textbook-chem")
    p_sess.add_argument("--domain", default=None)
    p_sess.add_argument("--model", default=None)
    p_sess.add_argument("--max-steps", type=int, default=8)
    p_sess.add_argument("--out", default=None)
    p_sess.set_defaults(func=cmd_session)

    p_draft = sub.add_parser("draft-tasks", help="Draft candidate tasks (A-B2)")
    p_draft.add_argument("--cartridge", required=True)
    p_draft.add_argument("--domain", required=True)
    p_draft.add_argument("--n", type=int, default=40)
    p_draft.set_defaults(func=cmd_draft_tasks)

    p_val = sub.add_parser("validate-tasks", help="Validate a domain task suite")
    p_val.add_argument("--domain", required=True)
    p_val.add_argument("--cartridge", default=None)
    p_val.add_argument(
        "--fair-questions",
        action="store_true",
        help="Reject questions that mention codes/IRIs/taxonomy/ontology/cartridge",
    )
    p_val.set_defaults(func=cmd_validate_tasks)

    p_tab = sub.add_parser("tables", help="Emit CSV/LaTeX tables from a run dir")
    p_tab.add_argument("--run", required=True)
    p_tab.add_argument("--out", default=None)
    p_tab.set_defaults(func=cmd_tables)

    p_rb = sub.add_parser(
        "reasonbench", help="Reasoner microbenchmark (B-E3, no LLM)"
    )
    p_rb.add_argument("--cartridge", default="mini-test")
    p_rb.add_argument("--n-positive", type=int, default=20)
    p_rb.add_argument("--n-negative", type=int, default=20)
    p_rb.add_argument("--seed", type=int, default=0)
    p_rb.add_argument("--out", default=None)
    p_rb.set_defaults(func=cmd_reasonbench)

    p_res = sub.add_parser("results-md", help="Generate RESULTS.md from a run dir")
    p_res.add_argument("--run", required=True)
    p_res.add_argument("--out", default=None)
    p_res.set_defaults(func=cmd_results_md)

    p_card = sub.add_parser("dataset-card", help="Generate a dataset card from a cartridge")
    p_card.add_argument("--cartridge", required=True)
    p_card.add_argument("--out", default=None)
    p_card.set_defaults(func=cmd_dataset_card)

    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
