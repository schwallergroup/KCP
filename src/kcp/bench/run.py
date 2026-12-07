"""Query every (benchmark, arm, model, run) cell and store one raw record per item.

Arms:

* ``one_shot``  - closed book: system prompt + question, one call;
* ``rag``       - BM25 top-k flattened-ABox documents in the prompt, one call;
* ``cartridge`` - the tool-using agent loop over the cartridge
  (``access_mode=cartridge_reason``).

Output: ``<out>/<benchmark>/<arm>/<model>/run<i>.jsonl`` (one record per item).
Runs are resumable: items already present without an error are skipped, errored
items are retried and appended (``kcp-bench grade`` keeps the last good record).
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from kcp.bench import rag
from kcp.bench.config import (
    CARTRIDGE_ACCESS_MODE,
    MAX_STEPS,
    MAX_TOKENS,
    MODELS,
    RAG_K,
    RUN_TEMPS,
    cartridge_for,
)
from kcp.bench.tasks import Task, tasks_for_benchmark
from kcp.datasets.io import iter_jsonl
from kcp.eval.agent import run_agent_task
from kcp.eval.backbone import OpenAICompatBackbone
from kcp.eval.dispatch import ToolDispatcher

ONE_SHOT_SYSTEM = (
    "You are a chemistry QA assistant. No tools are available; "
    "answer from your own knowledge. Answer the question; do not dump the "
    "ontology back."
)


@dataclass(frozen=True)
class Unit:
    """One model call (or agent episode) on one item."""

    benchmark: str
    arm: str
    model: str
    run_index: int
    task: Task

    def out_path(self, root: Path) -> Path:
        return root / self.benchmark / self.arm / self.model / f"run{self.run_index}.jsonl"


# --- shared resources --------------------------------------------------------
_rag_lock = threading.Lock()


@cache
def _rag_index_unlocked(cartridge: Path):
    tbox = cartridge / "ontology" / "tbox.owl"
    return rag.build_index(cartridge / "ontology" / "abox.ttl", tbox if tbox.is_file() else None)


def rag_index(benchmark: str):
    """(docs, bm25) for a benchmark's cartridge, built once and shared read-only."""
    with _rag_lock:
        return _rag_index_unlocked(cartridge_for(benchmark))


# The oxigraph-backed store is not thread-safe: one dispatcher per thread.
_local = threading.local()


def dispatcher(benchmark: str) -> ToolDispatcher:
    cache_ = _local.__dict__.setdefault("dispatchers", {})
    cartridge = cartridge_for(benchmark)
    if cartridge not in cache_:
        cache_[cartridge] = ToolDispatcher(
            cartridge,
            access_mode=CARTRIDGE_ACCESS_MODE,
            session_id=f"bench-{threading.get_ident()}",
        )
    return cache_[cartridge]


# --- one unit of work ----------------------------------------------------------
def _base_record(unit: Unit) -> dict[str, Any]:
    t, m = unit.task, MODELS[unit.model]
    return {
        "benchmark": unit.benchmark,
        "arm": unit.arm,
        "model_short": unit.model,
        "model_id": m.id,
        "run_index": unit.run_index,
        "temperature": RUN_TEMPS[unit.run_index],
        "item_id": t["_item_id"],
        "suite": t["_suite"],
        "group": t["_group"],
        "family": t["_family"],
        "hop": t["_hop"],
        "modality": t["_modality"],
        "input_form": t["_input_form"],
        "output_form": t["_output_form"],
        "question": str(t["question"]),
        "reasoning_mode": "on" if m.reasoning else "off",
    }


_EMPTY_RESULT: dict[str, Any] = {
    "answer": "",
    "reasoning_content": "",
    "reasoning_text": "",
    "tool_trace": [],
    "used_reason": False,
    "used_graph_query": False,
    "used_hierarchy_path": False,
    "n_steps": 0,
    "retrieved_iris": [],
    "tokens_in": 0,
    "tokens_out": 0,
    "latency_s": 0.0,
    "error": None,
    "fallback_reason": None,
    "retry_count": 0,
}


def _backbone(unit: Unit) -> OpenAICompatBackbone:
    m = MODELS[unit.model]
    return OpenAICompatBackbone(
        model=m.id,
        temperature=RUN_TEMPS[unit.run_index],
        max_tokens=MAX_TOKENS,
        max_retries=5,
        use_native_tools=unit.arm == "cartridge",
        reasoning="on" if m.reasoning else "off",
    )


def _run_cartridge(unit: Unit) -> dict[str, Any]:
    tr = run_agent_task(
        unit.task,
        dispatcher(unit.benchmark),
        _backbone(unit),
        backbone_policy="direct",
        domain=unit.benchmark,
        access_mode=CARTRIDGE_ACCESS_MODE,
        max_steps=MAX_STEPS,
    )
    ex = tr.extra or {}
    steps = ex.get("reasoning_steps") or []
    return {
        "answer": str(ex.get("answer") or ""),
        "reasoning_content": "\n\n".join(s["reasoning_content"] for s in steps if s.get("reasoning_content")),
        "reasoning_text": "\n\n".join(s["reasoning_text"] for s in steps if s.get("reasoning_text")),
        "tool_trace": ex.get("tool_trace") or [],
        "used_reason": bool(ex.get("used_reason")),
        "used_graph_query": bool(ex.get("used_graph_query")),
        "used_hierarchy_path": bool(ex.get("used_hierarchy_path")),
        "n_steps": int(tr.tool_calls or 0),
        "retrieved_iris": list(tr.grounding_iris or []),
        "tokens_in": int(tr.tokens_in or 0),
        "tokens_out": int(tr.tokens_out or 0),
        "latency_s": float(ex.get("latency_s") or 0.0),
        "error": tr.error,
        "fallback_reason": ex.get("fallback_reason"),
        "retry_count": int(ex.get("retry_count") or 0),
    }


def build_messages(unit: Unit) -> tuple[list[dict[str, str]], list[str]]:
    """Prompt for the single-call arms, plus the IRIs retrieved for it."""
    question = str(unit.task["question"])
    if unit.arm == "one_shot":
        return [
            {"role": "system", "content": ONE_SHOT_SYSTEM},
            {"role": "user", "content": question},
        ], []
    docs, bm25 = rag_index(unit.benchmark)
    hits = rag.retrieve(question, docs, bm25, RAG_K)
    return [
        {"role": "system", "content": rag.SYSTEM_WITH_CONTEXT},
        {"role": "user", "content": rag.user_content(question, rag.context_from_docs(hits))},
    ], [d.iri for d in hits]


def _run_single_call(unit: Unit) -> dict[str, Any]:
    messages, retrieved = build_messages(unit)
    resp = _backbone(unit).complete(messages, tools=None)
    return {
        **_EMPTY_RESULT,
        "answer": (resp.content or "").strip(),
        "reasoning_content": resp.reasoning_content or "",
        "reasoning_text": resp.reasoning_text or "",
        "n_steps": 1,
        "retrieved_iris": retrieved,
        "tokens_in": int(resp.tokens_in or 0),
        "tokens_out": int(resp.tokens_out or 0),
        "latency_s": float(resp.latency_s or 0.0),
        "fallback_reason": resp.fallback_reason,
        "retry_count": int(resp.retry_count or 0),
    }


def run_unit(unit: Unit) -> dict[str, Any]:
    """Execute one unit; failures are recorded in ``error``, never raised."""
    t0 = time.perf_counter()
    try:
        result = _run_cartridge(unit) if unit.arm == "cartridge" else _run_single_call(unit)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        result = {**_EMPTY_RESULT, "latency_s": time.perf_counter() - t0, "error": f"run_error: {exc}"}
    return {**_base_record(unit), **result}


# --- orchestration -------------------------------------------------------------
def completed_ids(path: Path) -> set[str]:
    """Item ids already recorded without an error, in ``path`` or its gzipped twin.

    Errored items are not counted, so a resumed run retries them.
    """
    done: set[str] = set()
    for p in (path, path.with_name(path.name + ".gz")):
        if p.is_file():
            done |= {str(r["item_id"]) for r in iter_jsonl(p) if not r.get("error")}
    return done


def build_queue(
    tasks: dict[str, Task],
    out_root: Path,
    *,
    benchmarks: Iterable[str],
    arms: Iterable[str],
    models: Iterable[str],
    runs: Iterable[int],
    limit: int | None = None,
) -> list[Unit]:
    """Pending units, run-major so the greedy run finishes first."""
    units: list[Unit] = []
    for run_index in runs:
        for benchmark in benchmarks:
            items = tasks_for_benchmark(tasks, benchmark)[:limit]
            for arm in arms:
                for model in models:
                    probe = Unit(benchmark, arm, model, run_index, {})
                    done = completed_ids(probe.out_path(out_root))
                    units += [Unit(benchmark, arm, model, run_index, t) for t in items if t["_item_id"] not in done]
    return units


_write_lock = threading.Lock()


def append_record(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def run_queue(units: list[Unit], out_root: Path, *, workers: int = 5) -> tuple[int, int]:
    """Run ``units`` in parallel, appending each record as it completes."""
    done = errors = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_unit, u): u for u in units}
        for fut in as_completed(futures):
            rec = fut.result()
            append_record(futures[fut].out_path(out_root), rec)
            done += 1
            errors += bool(rec.get("error"))
            if done % 25 == 0 or done == len(units):
                rate = done / max(time.perf_counter() - t0, 1e-9)
                eta_h = (len(units) - done) / rate / 3600
                print(f"[{done}/{len(units)}] errors={errors} {rate:.2f} units/s eta={eta_h:.1f}h", flush=True)
    return done, errors
