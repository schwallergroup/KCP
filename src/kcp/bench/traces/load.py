"""Loading + normalization of KCP rerun raw run records.

Read-only over ``results/raw/**/run*.jsonl.gz``. Provides a small, dependency-free
view over each record so the analysis modules can share one notion of
"the tool sequence", "which tools are real", and "how to join correctness".

Record schema (one JSON object per line), key fields used here::

    item_id, benchmark, arm, model_short, run_index, suite,
    question, answer, reasoning_mode, reasoning_content, reasoning_text,
    tool_trace[]  = [{step, tool, args, ok, error}, ...],
    used_reason, used_graph_query, used_hierarchy_path, n_steps,
    retrieved_iris[], tokens_in, tokens_out, latency_s,
    error, fallback_reason, retry_count

NOTE: ``tool_trace`` stores each call's *arguments*, not the tool's returned payload.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kcp.bench.config import FIGURES_ROOT, MODEL_ORDER, RAW_ROOT
from kcp.datasets.io import iter_jsonl
from kcp.paths import RESULTS_ROOT

RAW_DIR = RAW_ROOT
PER_ITEM_CSV = RESULTS_ROOT / "per_item.csv"
OUT_DIR = FIGURES_ROOT / "trace_analysis"

# The single file the prototype defaults to (per the plan).
DEFAULT_FILE = RAW_DIR / "acidbase" / "cartridge" / "glm" / "run0.jsonl.gz"

# --- tool vocabulary --------------------------------------------------------
# The six real tools exposed in the cartridge arm (access_mode=cartridge_reason),
# per src/kcp/server.py:49-78. Anything else the model "calls" is a hallucinated /
# invalid tool (server returns error="tool_not_available").
REAL_TOOLS: tuple[str, ...] = (
    "semantic_search",
    "get_manifest",
    "get_summary",
    "graph_query",
    "structure_op",
    "reason",
)
INVALID_STATE = "invalid_tool"  # bucket node for any non-real tool name
START = "START"
END = "END"

# Preferred left-to-right ordering when a fixed order helps (graphs / tables).
STATE_ORDER: tuple[str, ...] = (
    START,
    "semantic_search",
    "get_manifest",
    "get_summary",
    "graph_query",
    "structure_op",
    "reason",
    INVALID_STATE,
    END,
)

ARM_ORDER: tuple[str, ...] = ("one_shot", "rag", "cartridge")
BENCHMARK_ORDER: tuple[str, ...] = ("acidbase", "rxclass", "rxclass_2hop", "rxclass_3hop")

# Reasoning-capable models (the others carry no reasoning_content).
REASONING_MODELS: frozenset[str] = frozenset({"deepseek", "oss", "qwen", "glm"})


def normalize_tool(name: str | None) -> str:
    """Map a raw trace tool name to a graph state label.

    Real tools keep their name; everything else (e.g. ``final_answer``, ``final``,
    typos) collapses to :data:`INVALID_STATE` so the transition graph stays legible
    while the raw name is still recorded on the step for the stats tables.
    """
    if name in REAL_TOOLS:
        return name  # type: ignore[return-value]
    return INVALID_STATE


@dataclass
class Step:
    idx: int  # 1-based position in the trace
    tool: str  # raw tool name as recorded
    state: str  # normalized node label (real tool or INVALID_STATE)
    ok: bool
    error: str | None
    args: dict[str, Any]


@dataclass
class Trace:
    """A single item's run record with a normalized tool-step view."""

    rec: dict[str, Any]
    steps: list[Step] = field(default_factory=list)

    # -- convenience accessors ------------------------------------------------
    @property
    def item_id(self) -> str:
        return str(self.rec.get("item_id", ""))

    @property
    def arm(self) -> str:
        return str(self.rec.get("arm", ""))

    @property
    def model(self) -> str:
        return str(self.rec.get("model_short", ""))

    @property
    def benchmark(self) -> str:
        return str(self.rec.get("benchmark", ""))

    @property
    def run_index(self) -> int:
        return int(self.rec.get("run_index", 0) or 0)

    @property
    def reasoning_content(self) -> str:
        return self.rec.get("reasoning_content") or self.rec.get("reasoning_text") or ""

    @property
    def has_reasoning(self) -> bool:
        return bool(self.reasoning_content.strip())

    @property
    def retrieved_iris(self) -> list[str]:
        return [str(x) for x in (self.rec.get("retrieved_iris") or [])]

    @property
    def error(self) -> str | None:
        return self.rec.get("error")

    @property
    def fallback_reason(self) -> str | None:
        return self.rec.get("fallback_reason")

    @property
    def retry_count(self) -> int:
        return int(self.rec.get("retry_count", 0) or 0)

    def join_key(self) -> tuple[str, str, str, int]:
        """Key matching per_item.csv rows: (item_id, arm, model, run_index)."""
        return (self.item_id, self.arm, self.model, self.run_index)

    def state_sequence(self, terminals: bool = True) -> list[str]:
        """The tool states in order, optionally bracketed by START/END."""
        seq = [s.state for s in self.steps]
        if terminals:
            return [START, *seq, END]
        return seq

    def has_invalid_tool(self) -> bool:
        return any(s.state == INVALID_STATE for s in self.steps)

    def n_errors(self) -> int:
        return sum(1 for s in self.steps if not s.ok)


def build_trace(rec: dict[str, Any]) -> Trace:
    steps: list[Step] = []
    for i, raw in enumerate(rec.get("tool_trace") or [], start=1):
        name = raw.get("tool")
        args = raw.get("args")
        steps.append(
            Step(
                idx=int(raw.get("step", i) or i),
                tool=str(name) if name is not None else "<none>",
                state=normalize_tool(name),
                ok=bool(raw.get("ok", True)),
                error=raw.get("error"),
                args=args if isinstance(args, dict) else {"_raw": args},
            )
        )
    return Trace(rec=rec, steps=steps)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load one (optionally gzipped) JSONL run file, keeping every line incl. retries."""
    return list(iter_jsonl(path))


def load_traces(path: str | Path) -> list[Trace]:
    return [build_trace(r) for r in load_records(path)]


def iter_run_files(
    benchmarks: Iterable[str] | None = None,
    arms: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
    runs: Iterable[int] | None = None,
) -> Iterator[tuple[str, str, str, int, Path]]:
    """Yield (benchmark, arm, model, run_index, path) for existing run files.

    Ordered by the canonical MODEL/ARM/BENCHMARK orders for stable output.
    """
    benchmarks = list(benchmarks) if benchmarks is not None else list(BENCHMARK_ORDER)
    arms = list(arms) if arms is not None else list(ARM_ORDER)
    models = list(models) if models is not None else list(MODEL_ORDER)
    runs = list(runs) if runs is not None else [0, 1, 2]
    for bench in benchmarks:
        for arm in arms:
            for model in models:
                for run in runs:
                    p = RAW_DIR / bench / arm / model / f"run{run}.jsonl.gz"
                    if p.exists():
                        yield bench, arm, model, run, p


def parse_file_id(path: str | Path) -> dict[str, str]:
    """Best-effort (benchmark, arm, model, run) from a raw/ path layout."""
    p = Path(path)
    parts = p.parts
    info = {"benchmark": "", "arm": "", "model": "", "run": p.name.split(".")[0]}
    try:
        i = parts.index("raw")
        info["benchmark"], info["arm"], info["model"] = parts[i + 1 : i + 4]
    except (ValueError, IndexError):
        pass
    return info


# --- correctness join -------------------------------------------------------
_TRUTHY = {"1", "true", "True", "yes", "y"}


def load_correctness(
    per_item_csv: str | Path = PER_ITEM_CSV,
) -> dict[tuple[str, str, str, int], dict[str, bool]]:
    """Snapshot per_item.csv into {(item_id, arm, model, run_index): {strict, lenient, naive}}.

    Read-only. Returns an empty dict if the file is missing (grading may not have run
    yet, or is mid-rewrite).
    """
    path = Path(per_item_csv)
    if not path.exists():
        return {}
    out: dict[tuple[str, str, str, int], dict[str, bool]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                key = (
                    row["item_id"],
                    row["arm"],
                    row["model"],
                    int(row.get("run_index", 0) or 0),
                )
            except (KeyError, ValueError):
                continue
            out[key] = {m: (str(row.get(m, "")).strip() in _TRUTHY) for m in ("strict", "lenient", "naive")}
    return out
