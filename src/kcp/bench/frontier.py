"""Grade the frontier-model API runs with the same identity graders as the main matrix.

Two single-run result sets live under ``results/frontier``:

* ``closed_book/<suite>__<model>.jsonl.gz`` - every suite, no tools, no context;
* ``tool_modes/rxclass_multihop__<mode>__<model>.jsonl.gz`` - multi-hop rxclass
  under ``flat_rag``, ``cartridge`` and ``cartridge_reason`` access modes.

Each record carries at least ``{"id", "answer"}``. The output is one tidy
``per_item.csv`` with a ``setting`` column (``closed_book`` or the access mode).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kcp.bench.config import FRONTIER_ROOT
from kcp.bench.grade import Graders, write_csv
from kcp.bench.tasks import Task, load_all_tasks
from kcp.datasets.io import iter_jsonl

MODEL_DISPLAY = {
    "claude-opus-5": "Claude Opus 5",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "gpt-5.6-sol": "GPT-5.6",
}
FRONTIER_ORDER = tuple(MODEL_DISPLAY.values())


def _item_id(suite: str, bare_id: str) -> str:
    return f"{suite}:{bare_id}"


def _rows(path: Path, suite: str, setting: str, model_id: str, tasks: dict[str, Task], grade: Graders):
    for rec in iter_jsonl(path):
        task = tasks[_item_id(suite, str(rec["id"]))]
        verdict = grade(str(rec.get("answer") or ""), task)
        yield {
            "setting": setting,
            "model": MODEL_DISPLAY.get(model_id, model_id),
            "model_id": model_id,
            "benchmark": task["_benchmark"],
            "suite": task["_suite"],
            "item_id": task["_item_id"],
            "strict": verdict.strict,
            "lenient": verdict.lenient,
            "naive": verdict.naive,
            "used_reason": bool(rec.get("used_reason")),
            "used_graph_query": bool(rec.get("used_graph_query")),
        }


def grade_frontier(root: Path = FRONTIER_ROOT) -> list[dict[str, Any]]:
    tasks, grade = load_all_tasks(), Graders()
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "closed_book").glob("*.jsonl.gz")):
        suite, model_id = path.name.removesuffix(".jsonl.gz").split("__")
        rows += _rows(path, suite, "closed_book", model_id, tasks, grade)
    for path in sorted((root / "tool_modes").glob("*.jsonl.gz")):
        suite, mode, model_id = path.name.removesuffix(".jsonl.gz").split("__")
        rows += _rows(path, suite, mode, model_id, tasks, grade)
    return rows


def grade(out_path: Path, root: Path = FRONTIER_ROOT) -> list[dict[str, Any]]:
    rows = grade_frontier(root)
    write_csv(out_path, rows)
    return rows
