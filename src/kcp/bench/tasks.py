"""Load every benchmark task, keyed by a globally unique item id.

Faceting metadata is added under ``_``-prefixed keys; the grader fields of each
task are left untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kcp.bench.config import ACIDBASE_SUITES
from kcp.datasets.io import read_jsonl
from kcp.paths import TASKS_ROOT

Task = dict[str, Any]


def _facets(
    item_id: str,
    benchmark: str,
    suite: str,
    *,
    group: str,
    family: str = "",
    hop: str = "",
    modality: str = "",
    input_form: str = "",
    output_form: str = "",
) -> dict[str, str]:
    return {
        "_item_id": item_id,
        "_benchmark": benchmark,
        "_suite": suite,
        "_group": group,
        "_family": family,
        "_hop": hop,
        "_modality": modality,
        "_input_form": input_form,
        "_output_form": output_form,
    }


def load_all_tasks(root: Path = TASKS_ROOT) -> dict[str, Task]:
    tasks: dict[str, Task] = {}

    for suite, (in_form, out_form) in ACIDBASE_SUITES.items():
        for row in read_jsonl(root / suite / "tasks.jsonl"):
            item_id = f"{suite}:{row['id']}"
            row.update(_facets(item_id, "acidbase", suite, group=suite, input_form=in_form, output_form=out_form))
            tasks[item_id] = row

    for row in read_jsonl(root / "rxclass" / "tasks.jsonl"):
        item_id = f"rxclass:{row['id']}"
        family = str(row.get("family", ""))
        row.update(_facets(item_id, "rxclass", "rxclass", group=family.split("-")[0], family=family))
        tasks[item_id] = row

    for row in read_jsonl(root / "rxclass_multihop" / "tasks.jsonl"):
        hop = int(row.get("hop_count") or 0)
        item_id = f"rxclass_multihop:{row['id']}"
        family = str(row.get("family", ""))
        row.update(
            _facets(
                item_id,
                f"rxclass_{hop}hop",
                "rxclass_multihop",
                group=family.split("-")[0],
                family=family,
                hop=str(hop),
                modality=str(row.get("modality") or ""),
            )
        )
        tasks[item_id] = row

    return tasks


def tasks_for_benchmark(tasks: dict[str, Task], benchmark: str) -> list[Task]:
    return [t for t in tasks.values() if t["_benchmark"] == benchmark]
