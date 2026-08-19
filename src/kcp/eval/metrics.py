"""Eval metrics and run report writers.

``hallucination_rate`` (metrics_version 2, factorial/session kinds):
  Of records where the model made a factual claim (cited IRIs and/or the task
  required grounding), the fraction whose cited IRIs are absent from the read
  set (``verifiable_count < len(cited)``) or which cited nothing while the
  task required grounding (``claimed_without_iri > 0`` / not grounded when
  grounding was required). When verifiable info is missing, falls back to
  ``claimed_without_iri`` / grounded heuristics.

LLM-dependent metrics are ``None`` for ``cq`` / ``replay`` kinds.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METRICS_VERSION = 2

LLM_METRIC_KINDS = frozenset({"factorial", "annotation", "session"})


@dataclass
class TaskRecord:
    """One evaluated task (CQ, replay, or live)."""

    task_id: str
    domain: str = ""
    access_mode: str = ""
    backbone_policy: str = ""
    tags: list[str] = field(default_factory=list)
    correct: bool = False
    grounded: bool = False
    grounding_iris: list[str] = field(default_factory=list)
    claimed_without_iri: int = 0
    false_positive_ids: int = 0
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    validation_pass: bool | None = None
    consistency_violation: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _record_is_claim(r: TaskRecord) -> bool:
    if r.grounding_iris:
        return True
    if r.claimed_without_iri > 0:
        return True
    # Task required grounding if tags include grounding or extra says so.
    if "grounding" in (r.tags or []):
        return True
    return False


def _record_hallucinated(r: TaskRecord) -> bool:
    extra = r.extra or {}
    cited = list(r.grounding_iris or [])
    verifiable_count = extra.get("verifiable_count")
    if cited and verifiable_count is not None:
        try:
            if int(verifiable_count) < len(cited):
                return True
        except (TypeError, ValueError):
            pass
        return False
    if not cited and (r.claimed_without_iri > 0 or not r.grounded):
        # Cited nothing while treated as an ungrounded claim.
        return _record_is_claim(r)
    return False


def score_records(
    records: list[TaskRecord],
    *,
    kind: str = "factorial",
) -> dict[str, Any]:
    """Aggregate outcome variables from §9 / phase notes."""
    n = len(records)
    empty = {
        "n": 0,
        "task_accuracy": 0.0,
        "multi_hop_accuracy": None,
        "hallucination_rate": None,
        "provenance_coverage": None,
        "citation_precision": None,
        "authored_validation_pass_rate": None,
        "consistency_violations": 0,
        "mean_tool_calls": None,
        "mean_tokens": None,
        "mean_wall_clock_s": None,
        "tokens_per_correct": None,
        "tool_calls_per_correct": None,
        "accuracy_per_kilotoken": None,
        "false_positive_ids": 0,
        "metrics_version": METRICS_VERSION,
        "kind": kind,
    }
    if n == 0:
        return empty

    correct = sum(1 for r in records if r.correct)
    multi = [r for r in records if "multi-hop" in r.tags]
    multi_ok = sum(1 for r in multi if r.correct)
    grounded_n = sum(1 for r in records if r.grounded)
    val = [r for r in records if r.validation_pass is not None]
    val_ok = sum(1 for r in val if r.validation_pass)
    cons = sum(1 for r in records if r.consistency_violation)
    tools = sum(r.tool_calls for r in records)
    tokens = sum(r.tokens_in + r.tokens_out for r in records)
    fp_ids = sum(int(r.false_positive_ids) for r in records)

    correct_n = correct
    tokens_total = tokens
    tools_total = tools
    tokens_per_correct: float | None
    tools_per_correct: float | None
    accuracy_per_kilotoken: float | None
    if correct_n > 0:
        tokens_per_correct = tokens_total / correct_n
        tools_per_correct = tools_total / correct_n
    else:
        tokens_per_correct = None
        tools_per_correct = None
    if tokens_total > 0:
        accuracy_per_kilotoken = (correct_n / n) / (tokens_total / 1000.0)
    else:
        accuracy_per_kilotoken = None

    wall_clocks = [
        float((r.extra or {}).get("wall_clock_s") or 0.0) for r in records
    ]
    mean_wall_clock_s = (sum(wall_clocks) / n) if n else None

    llm_ok = kind in LLM_METRIC_KINDS
    if llm_ok:
        claims = [r for r in records if _record_is_claim(r)]
        hall = sum(1 for r in claims if _record_hallucinated(r))
        hallucination_rate: float | None = (
            (hall / len(claims)) if claims else 0.0
        )
        provenance_coverage: float | None = grounded_n / n
        prec_vals = [
            float(r.extra["citation_precision"])
            for r in records
            if (r.extra or {}).get("citation_precision") is not None
        ]
        citation_precision: float | None = (
            (sum(prec_vals) / len(prec_vals)) if prec_vals else None
        )
        mean_tool_calls: float | None = tools / n
        mean_tokens: float | None = tokens / n
    else:
        hallucination_rate = None
        provenance_coverage = None
        citation_precision = None
        mean_tool_calls = None
        mean_tokens = None

    return {
        "n": n,
        "task_accuracy": correct / n,
        "multi_hop_accuracy": (multi_ok / len(multi)) if multi else None,
        "hallucination_rate": hallucination_rate,
        "provenance_coverage": provenance_coverage,
        "citation_precision": citation_precision,
        "authored_validation_pass_rate": (val_ok / len(val)) if val else None,
        "consistency_violations": cons,
        "mean_tool_calls": mean_tool_calls,
        "mean_tokens": mean_tokens,
        "mean_wall_clock_s": mean_wall_clock_s,
        "tokens_per_correct": tokens_per_correct,
        "tool_calls_per_correct": tools_per_correct,
        "accuracy_per_kilotoken": accuracy_per_kilotoken,
        "false_positive_ids": fp_ids,
        "metrics_version": METRICS_VERSION,
        "kind": kind,
    }


def group_summary(
    records: list[TaskRecord], *, kind: str = "factorial"
) -> dict[str, Any]:
    """Factorial cell summaries keyed by policy|mode|domain."""
    buckets: dict[str, list[TaskRecord]] = defaultdict(list)
    for r in records:
        key = f"{r.backbone_policy}|{r.access_mode}|{r.domain}"
        buckets[key].append(r)
    return {k: score_records(v, kind=kind) for k, v in sorted(buckets.items())}


def write_run_report(
    records: list[TaskRecord],
    out_dir: str | Path,
    *,
    meta: dict[str, Any] | None = None,
    kind: str = "factorial",
) -> Path:
    """Write results.jsonl + summary.json under out_dir; return out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(asdict(r), default=str) + "\n")

    meta_out = dict(meta or {})
    meta_out.setdefault("metrics_version", METRICS_VERSION)
    summary = {
        "generated_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "meta": meta_out,
        "metrics_version": METRICS_VERSION,
        "kind": kind,
        "overall": score_records(records, kind=kind),
        "by_cell": group_summary(records, kind=kind),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return out


def new_run_dir(runs_root: str | Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(runs_root) / stamp
    path.mkdir(parents=True, exist_ok=False)
    return path
