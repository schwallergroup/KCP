#!/usr/bin/env python3
"""Run the multi-hop chemistry suites into a timestamped results tree.

Runs acid-base and rxclass exact-hop suites with access_mode=cartridge_reason,
model reasoning enabled where supported, temperature 0 and an 8-step budget,
capturing the full per-item tool trace (names, args, outcomes, used_reason /
used_graph_query / used_hierarchy_path) via kcp.eval.live.run_agent_task.

Layout under results/multihop_reasoning_<UTC>/:
  run_manifest.json          git SHA, models, params, resolved tool sets
  tasks/<group>.jsonl        immutable snapshot of each suite as run
  raw/<group>/<model>.jsonl  one TaskRecord per line (resumable by task id)
  logs/<full|smoke>.log      run log

Live models cost API budget: this repo never launches a live run without
explicit approval (project_notes/plans/tier_a_agent.md 3). Use --mock for the
offline smoke; without --execute the script only prepares the tree + manifest
and prints the exact live command to hand off.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kcp.eval.backbone import (  # noqa: E402
    BackboneResponse,
    MockBackbone,
    OpenAICompatBackbone,
    load_epfl_env,
    model_supports_reasoning,
)
from kcp.eval.dispatch import ToolDispatcher  # noqa: E402
from kcp.eval.live import run_agent_task  # noqa: E402
from kcp.eval.tasks_tools import validate_task_suite  # noqa: E402
from kcp.manifest import load_cartridge  # noqa: E402
from kcp.store import KcpStore  # noqa: E402

TASKS_ROOT = ROOT / "evals" / "tasks"
ACCESS_MODE = "cartridge_reason"
MAX_STEPS = 8
TEMPERATURE = 0.0

# short -> model id. Four configured arms (Apertus intentionally excluded).
MODELS = {
    "oss": "openai/gpt-oss-120b",
    "deepseek": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "qwen": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "mistral": "mistralai/Mistral-Small-3.2-24B-Instruct-2506-bfloat16",
}

# group -> (cartridge dir name, suite dir name, hop_count filter or None).
GROUPS = {
    "acidbase_2hop": ("chebi-acidbase", "acidbase_multihop_2", None),
    "acidbase_3hop": ("chebi-acidbase", "acidbase_multihop_3", None),
    "rxclass_2hop": ("rxclass-core", "rxclass_multihop", 2),
    "rxclass_3hop": ("rxclass-core", "rxclass_multihop", 3),
}


def load_group_tasks(suite: str, hop: int | None) -> list[dict[str, Any]]:
    path = TASKS_ROOT / suite / "tasks.jsonl"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return [r for r in rows if hop is None or r.get("hop_count") == hop]


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                ids.add(str(json.loads(line)["task_id"]))
            except Exception:  # noqa: BLE001
                pass
    return ids


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mock_backbone() -> MockBackbone:
    """Two-step script: one graph_query tool call, then a final answer.

    Proves the tool loop, trace capture and used_* flags offline without a
    provider. Correctness of the answer is irrelevant for a smoke.
    """

    def script(messages: list[dict[str, Any]]) -> BackboneResponse:
        called = any(m.get("role") == "tool" for m in messages)
        if not called:
            return BackboneResponse(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "graph_query",
                        "arguments": {"sparql": "ASK { ?s ?p ?o }"},
                    }
                ],
            )
        return BackboneResponse(
            content=json.dumps({"final_answer": "smoke", "grounding_iris": []})
        )

    return MockBackbone(script)


def make_backbone(model: str, reasoning: str, mock: bool):
    if mock:
        return _mock_backbone()
    return OpenAICompatBackbone(
        model=model,
        temperature=TEMPERATURE,
        max_tokens=2000,
        max_retries=5,
        use_native_tools=True,
        reasoning=reasoning,
    )


def run(args: argparse.Namespace) -> int:
    groups = (
        [g.strip() for g in args.groups.split(",") if g.strip()]
        if args.groups
        else list(GROUPS)
    )
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else (["oss"] if args.smoke else list(MODELS))
    )
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model short name: {m}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out or (ROOT / "results" / f"multihop_reasoning_{stamp}")
    (run_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    # Snapshot + preflight-validate every group's tasks.
    dispatchers: dict[str, ToolDispatcher] = {}
    group_tasks: dict[str, list[dict]] = {}
    tool_sets: dict[str, list[str]] = {}
    snapshots: dict[str, str] = {}
    for group in groups:
        cart_name, suite, hop = GROUPS[group]
        tasks = load_group_tasks(suite, hop)
        group_tasks[group] = tasks
        snap = run_dir / "tasks" / f"{group}.jsonl"
        snap.write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks),
            encoding="utf-8",
        )
        snapshots[group] = sha256(snap)
        cart = ROOT / "cartridges" / cart_name
        store = KcpStore.from_cartridge(load_cartridge(cart))
        errors = validate_task_suite(tasks, store=store, fair_questions=True)
        if errors:
            raise SystemExit(f"preflight failed for {group}: {errors[:5]}")
        disp = ToolDispatcher(cart, access_mode=ACCESS_MODE, session_id="multihop")
        dispatchers[group] = disp
        tool_sets[group] = sorted(disp.tool_names)
        print(f"preflight ok: {group} ({len(tasks)} tasks, cart={cart_name})", flush=True)

    reasoning_by_model = {
        m: ("on" if model_supports_reasoning(MODELS[m]) else "off") for m in models
    }
    manifest = {
        "created_utc": stamp,
        "git_sha": git_sha(),
        "access_mode": ACCESS_MODE,
        "temperature": TEMPERATURE,
        "max_steps": MAX_STEPS,
        "metrics_version": 2,
        "mock": bool(args.mock),
        "smoke": bool(args.smoke),
        "models": {m: MODELS[m] for m in models},
        "reasoning_by_model": reasoning_by_model,
        "reasoning_unsupported": [m for m in models if reasoning_by_model[m] == "off"],
        "groups": {g: {"n_tasks": len(group_tasks[g]), "sha256": snapshots[g],
                       "tool_set": tool_sets[g]} for g in groups},
        "expected_agent_runs": sum(len(group_tasks[g]) for g in groups) * len(models),
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"run dir: {run_dir}", flush=True)
    print(f"expected agent runs: {manifest['expected_agent_runs']}", flush=True)

    if not args.execute and not args.mock:
        print("\n-- prepared only (no live run). To execute the live campaign:", flush=True)
        print(
            f"  python scripts/run_multihop_eval.py --execute --out {run_dir}",
            flush=True,
        )
        return 0

    if not args.mock:
        load_epfl_env()

    log = (run_dir / "logs" / ("smoke.log" if args.smoke else "full.log")).open(
        "a", encoding="utf-8"
    )
    for group in groups:
        tasks = group_tasks[group]
        if args.smoke or args.limit:
            tasks = tasks[: (args.limit or 2)]
        disp = dispatchers[group]
        for short in models:
            model = MODELS[short]
            reasoning = reasoning_by_model[short]
            out = run_dir / "raw" / group / f"{short}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            done = existing_ids(out)
            todo = [t for t in tasks if str(t["id"]) not in done]
            print(f"=== {group} / {short} ({model}, reasoning={reasoning}): "
                  f"{len(done)} done, {len(todo)} to run ===", flush=True)
            if not todo:
                continue
            backbone = make_backbone(model, reasoning, args.mock)
            with out.open("a", encoding="utf-8") as fh:
                for i, task in enumerate(todo, 1):
                    t0 = time.perf_counter()
                    rec = run_agent_task(
                        task, disp, backbone,
                        backbone_policy="direct", domain=group,
                        access_mode=ACCESS_MODE, max_steps=MAX_STEPS,
                    )
                    row = dataclasses.asdict(rec)
                    fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                    fh.flush()
                    dt = time.perf_counter() - t0
                    ex = rec.extra or {}
                    line = (f"[{group}/{short} {i}/{len(todo)}] {rec.task_id} "
                            f"{dt:.1f}s used_reason={ex.get('used_reason')} "
                            f"used_gq={ex.get('used_graph_query')} err={rec.error}")
                    print(line, flush=True)
                    log.write(line + "\n")
    log.close()
    print("Done.", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Run directory (default: timestamped)")
    ap.add_argument("--models", default="", help="Comma-separated model short names")
    ap.add_argument("--groups", default="", help="Comma-separated group names")
    ap.add_argument("--smoke", action="store_true", help="2 tasks/group, model=oss")
    ap.add_argument("--mock", action="store_true", help="Offline scripted backbone")
    ap.add_argument("--execute", action="store_true", help="Run live models (spends budget)")
    ap.add_argument("--limit", type=int, default=None, help="Cap tasks per group")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
