"""Session runner: multi-step tasks against one shared dispatcher (Point B)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from kcp.eval.backbone import Backbone
from kcp.eval.dispatch import ToolDispatcher
from kcp.eval.live import load_tasks, run_agent_task
from kcp.eval.metrics import TaskRecord, score_records
from kcp.eval.paths import EVALS_ROOT, cartridge_path
from kcp.store import GRAPH_ABOX, GRAPH_TBOX, authored_graph_iri


def sessions_dir() -> Path:
    return EVALS_ROOT / "sessions"


def load_session(path: str | Path) -> list[dict[str, Any]]:
    """Load session steps (same JSONL shape as tasks, plus optional depends_on)."""
    return load_tasks(path, validate=True)


def _authored_stats(dispatcher: ToolDispatcher) -> dict[str, Any]:
    graph = authored_graph_iri(dispatcher.session_id)
    quads = dispatcher.store.quads_in_graph(graph)
    # Count statement nodes via provenance when possible; fall back to quad count.
    return {
        "authored_quads": len(quads),
        "authored_graph": graph,
    }


def run_session(
    steps: Sequence[dict[str, Any]],
    dispatcher: ToolDispatcher,
    backbone: Backbone,
    *,
    backbone_policy: str = "direct",
    domain: str = "",
    access_mode: str = "",
    max_steps: int = 8,
    model: str | None = None,
    on_record: Callable[[TaskRecord], None] | None = None,
) -> tuple[list[TaskRecord], dict[str, Any]]:
    """
    Execute ordered tasks against **one** dispatcher/store/session.

    Returns per-step records plus a session summary. Populates
    ``validation_pass`` from authored-graph instrumentation after each step.
    """
    tbox_hash0 = dispatcher.store.graph_hash(GRAPH_TBOX)
    abox_hash0 = dispatcher.store.graph_hash(GRAPH_ABOX)
    records: list[TaskRecord] = []

    for idx, task in enumerate(steps):
        rec = run_agent_task(
            task,
            dispatcher,
            backbone,
            backbone_policy=backbone_policy,
            domain=domain,
            access_mode=access_mode,
            max_steps=max_steps,
        )
        stats = _authored_stats(dispatcher)
        # Probe whether validate was used successfully: look for validated quads
        # or explicit tool outcomes is hard offline; use validation_pass from
        # tags / whether authored content is queryable after validate tools.
        # Heuristic: if cartridge_build and authored quads exist after this step,
        # check ASK for any validated content; else None for read-only modes.
        validation_pass: bool | None = None
        if access_mode == "cartridge_build":
            # If the model asserted something, validation_pass is True when
            # validated graph gained triples vs start of session step.
            val_n = dispatcher.store.count_quads(
                "https://kcp.dev/graph/validated"
            )
            if stats["authored_quads"] > 0 or val_n > 0:
                validation_pass = val_n > 0
            else:
                validation_pass = None
        rec.validation_pass = validation_pass
        rec.extra = {
            **dict(rec.extra or {}),
            "step_index": idx,
            "model": model,
            **stats,
            "tbox_hash": dispatcher.store.graph_hash(GRAPH_TBOX),
            "abox_hash": dispatcher.store.graph_hash(GRAPH_ABOX),
        }
        records.append(rec)
        if on_record is not None:
            on_record(rec)

    tbox_ok = dispatcher.store.graph_hash(GRAPH_TBOX) == tbox_hash0
    abox_ok = dispatcher.store.graph_hash(GRAPH_ABOX) == abox_hash0
    summary = score_records(records, kind="session")
    summary["read_only_invariant_ok"] = tbox_ok and abox_ok
    summary["tbox_unchanged"] = tbox_ok
    summary["abox_unchanged"] = abox_ok
    return records, summary


def run_session_file(
    name: str,
    *,
    backbone: Backbone,
    cartridge_id: str,
    access_modes: Sequence[str] = ("cartridge_build", "cartridge_reason"),
    backbone_policy: str = "direct",
    domain: str = "",
    model: str | None = None,
    embedder=None,
    clock=None,
    max_steps: int = 8,
    on_record: Callable[[TaskRecord], None] | None = None,
    skip_keys: set[tuple[str, str, str]] | None = None,
) -> list[TaskRecord]:
    """Load ``evals/sessions/<name>.jsonl`` and run paired access-mode controls."""
    path = sessions_dir() / f"{name}.jsonl"
    steps = load_session(path)
    all_records: list[TaskRecord] = []
    for mode in access_modes:
        dispatcher = ToolDispatcher(
            cartridge_path(cartridge_id),
            access_mode=mode,
            embedder=embedder,
            clock=clock,
            session_id=f"session-{name}-{mode}",
        )
        # Filter skipped steps for resume.
        pending = []
        for task in steps:
            key = (model or "", mode, str(task["id"]))
            if skip_keys and key in skip_keys:
                continue
            pending.append(task)
        if not pending:
            continue
        recs, _ = run_session(
            pending,
            dispatcher,
            backbone,
            backbone_policy=backbone_policy,
            domain=domain or name,
            access_mode=mode,
            max_steps=max_steps,
            model=model,
            on_record=on_record,
        )
        all_records.extend(recs)
    return all_records
