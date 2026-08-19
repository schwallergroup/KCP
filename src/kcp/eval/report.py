"""Incremental run sink: append JSON + rewrite summary + refresh figures per item."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kcp.eval import figures as figmod
from kcp.eval.metrics import (
    METRICS_VERSION,
    TaskRecord,
    group_summary,
    score_records,
)
from kcp.eval.paths import FIGURES_ROOT, model_slug


def new_figures_run_dir(root: str | Path | None = None) -> Path:
    """Create figures/<UTC-stamp>/ for an incremental local eval run."""
    base = Path(root) if root is not None else FIGURES_ROOT
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = base / stamp
    path.mkdir(parents=True, exist_ok=False)
    return path


def _to_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, TaskRecord):
        d = asdict(item)
        # Flatten model from extra for plotting convenience.
        if d.get("extra", {}).get("model") and "model" not in d:
            d["model"] = d["extra"]["model"]
        return d
    if is_dataclass(item):
        return asdict(item)
    if isinstance(item, dict):
        return dict(item)
    raise TypeError(f"unsupported record type: {type(item)!r}")


class RunSink:
    """
    Per-item flush into a run directory.

    After every ``record()`` call:
      1. append to ``{subdir}/results.jsonl``
      2. rewrite ``{subdir}/summary.json``
      3. regenerate the relevant PNG(s)
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        meta: dict[str, Any] | None = None,
        on_flush: Callable[[str, list[dict[str, Any]]], None] | None = None,
        preload: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta or {})
        self.on_flush = on_flush
        self._records: dict[str, list[dict[str, Any]]] = {
            "cq": [],
            "replay": [],
            "factorial": [],
            "annotation": [],
            "session": [],
            "reasonbench": [],
        }
        if preload:
            self.preload()

    def _subdir(self, kind: str, *, model: str | None = None) -> Path:
        if kind == "cq":
            return self.out_dir / "cq"
        if kind == "replay":
            return self.out_dir / "replay"
        if kind == "factorial":
            if model:
                return self.out_dir / "factorial" / model_slug(model)
            return self.out_dir / "factorial"
        if kind == "annotation":
            if model:
                return self.out_dir / "annotation" / model_slug(model)
            return self.out_dir / "annotation"
        if kind == "session":
            return self.out_dir / "session"
        if kind == "reasonbench":
            return self.out_dir / "reasonbench"
        return self.out_dir / kind

    def _write_summary(self, kind: str, records: list[dict[str, Any]], sub: Path) -> None:
        sub.mkdir(parents=True, exist_ok=True)
        # Prefer TaskRecord scoring when fields look like tasks.
        task_like = [
            TaskRecord(
                task_id=str(r.get("task_id") or r.get("id") or ""),
                domain=str(r.get("domain") or r.get("cartridge") or ""),
                access_mode=str(r.get("access_mode") or ""),
                backbone_policy=str(r.get("backbone_policy") or ""),
                tags=list(r.get("tags") or []),
                correct=bool(r.get("correct") or r.get("passed")),
                grounded=bool(r.get("grounded")),
                grounding_iris=list(r.get("grounding_iris") or []),
                claimed_without_iri=int(r.get("claimed_without_iri") or 0),
                false_positive_ids=int(
                    r.get("false_positive_ids")
                    or (r.get("extra") or {}).get("false_positive_ids")
                    or 0
                ),
                tool_calls=int(r.get("tool_calls") or 0),
                tokens_in=int(r.get("tokens_in") or 0),
                tokens_out=int(r.get("tokens_out") or 0),
                validation_pass=r.get("validation_pass"),
                consistency_violation=bool(r.get("consistency_violation")),
                error=r.get("error"),
                extra=dict(r.get("extra") or {}),
            )
            for r in records
        ]
        meta_out = dict(self.meta)
        meta_out.setdefault("metrics_version", METRICS_VERSION)
        summary: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
            "kind": kind,
            "meta": meta_out,
            "metrics_version": METRICS_VERSION,
            "n": len(records),
            "overall": score_records(task_like, kind=kind),
            "by_cell": group_summary(task_like, kind=kind),
        }
        if kind == "annotation":
            tp = sum(int((r.get("extra") or {}).get("tp") or 0) for r in records)
            fp = sum(int((r.get("extra") or {}).get("fp") or 0) for r in records)
            fn = sum(int((r.get("extra") or {}).get("fn") or 0) for r in records)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (
                (2 * precision * recall / (precision + recall))
                if (precision + recall)
                else 0.0
            )
            summary["annotation_micro"] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        (sub / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def _refresh_figures(self, kind: str, model: str | None = None) -> None:
        if kind == "cq":
            figmod.refresh_cq_pass_rate(self._records["cq"], self.out_dir / "cq")
        elif kind == "replay":
            figmod.refresh_replay_status(
                self._records["replay"], self.out_dir / "replay"
            )
        elif kind == "factorial":
            all_fac = self._records["factorial"]
            figmod.refresh_factorial_by_model(all_fac, self.out_dir)
            figmod.refresh_cost_scatter(all_fac, self.out_dir / "factorial")
            if model:
                model_recs = [r for r in all_fac if r.get("model") == model]
                figmod.refresh_factorial_heatmap(
                    model_recs,
                    self._subdir("factorial", model=model),
                    title=f"Accuracy — {model.split('/')[-1]}",
                )
                figmod.refresh_cost_scatter(
                    model_recs, self._subdir("factorial", model=model)
                )
            else:
                figmod.refresh_factorial_heatmap(
                    all_fac, self.out_dir / "factorial", title="Accuracy (all models)"
                )
        elif kind == "annotation":
            all_ann = self._records["annotation"]
            figmod.refresh_annotation_f1(all_ann, self.out_dir / "annotation")
            if model:
                model_recs = [r for r in all_ann if r.get("model") == model]
                figmod.refresh_annotation_f1(
                    model_recs,
                    self._subdir("annotation", model=model),
                    filename="f1.png",
                )
        elif kind == "session":
            figmod.refresh_session_by_step(
                self._records["session"], self.out_dir / "session"
            )
        elif kind == "reasonbench":
            figmod.refresh_reasonbench(
                self._records["reasonbench"], self.out_dir / "reasonbench"
            )

    def record(
        self,
        kind: str,
        item: Any,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Append one result, rewrite summary, regenerate figures immediately."""
        if kind not in self._records:
            raise ValueError(f"unknown kind {kind!r}")
        row = _to_dict(item)
        if model and "model" not in row:
            row["model"] = model
        if model:
            extra = dict(row.get("extra") or {})
            extra.setdefault("model", model)
            row["extra"] = extra

        self._records[kind].append(row)
        sub = self._subdir(kind, model=model)
        sub.mkdir(parents=True, exist_ok=True)
        with (sub / "results.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

        # Per-model summary when model-scoped; also keep kind-level rollup.
        kind_records = self._records[kind]
        if model:
            model_records = [r for r in kind_records if r.get("model") == model]
            self._write_summary(kind, model_records, sub)
        self._write_summary(kind, kind_records, self._subdir(kind))

        self._refresh_figures(kind, model=model)
        if self.on_flush is not None:
            self.on_flush(kind, kind_records)
        return row

    def records(self, kind: str) -> list[dict[str, Any]]:
        return list(self._records[kind])

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError:
                continue
        return rows

    def preload(self) -> None:
        """Load existing results into memory (no re-append) for resume."""
        for kind in ("cq", "replay"):
            rows = self._read_jsonl(self._subdir(kind) / "results.jsonl")
            self._records[kind] = rows
        fac_root = self._subdir("factorial")
        fac_rows: list[dict[str, Any]] = []
        if fac_root.is_dir():
            for path in sorted(fac_root.glob("*/results.jsonl")):
                fac_rows.extend(self._read_jsonl(path))
        # Prefer per-model files; fall back to top-level if present.
        if not fac_rows:
            fac_rows = self._read_jsonl(fac_root / "results.jsonl")
        self._records["factorial"] = fac_rows
        ann_root = self._subdir("annotation")
        ann_rows: list[dict[str, Any]] = []
        if ann_root.is_dir():
            for path in sorted(ann_root.glob("*/results.jsonl")):
                ann_rows.extend(self._read_jsonl(path))
        if not ann_rows:
            ann_rows = self._read_jsonl(ann_root / "results.jsonl")
        self._records["annotation"] = ann_rows
        self._records["session"] = self._read_jsonl(
            self._subdir("session") / "results.jsonl"
        )
        self._records["reasonbench"] = self._read_jsonl(
            self._subdir("reasonbench") / "results.jsonl"
        )

    def factorial_skip_keys(self) -> set[tuple]:
        """Keys already completed (with optional reasoning)."""
        keys: set[tuple] = set()
        for r in self._records["factorial"]:
            model = str(r.get("model") or (r.get("extra") or {}).get("model") or "")
            reasoning = str(
                (r.get("extra") or {}).get("reasoning") or r.get("reasoning") or "off"
            )
            keys.add(
                (
                    model,
                    str(r.get("access_mode") or ""),
                    str(r.get("domain") or ""),
                    str(r.get("backbone_policy") or ""),
                    reasoning,
                    str(r.get("task_id") or ""),
                )
            )
            # Legacy 5-tuple for older resumes.
            keys.add(
                (
                    model,
                    str(r.get("access_mode") or ""),
                    str(r.get("domain") or ""),
                    str(r.get("backbone_policy") or ""),
                    str(r.get("task_id") or ""),
                )
            )
        return keys

    def session_skip_keys(self) -> set[tuple[str, str, str]]:
        """Keys already completed: (model, access_mode, task_id)."""
        keys: set[tuple[str, str, str]] = set()
        for r in self._records.get("session") or []:
            model = str(r.get("model") or (r.get("extra") or {}).get("model") or "")
            keys.add(
                (
                    model,
                    str(r.get("access_mode") or ""),
                    str(r.get("task_id") or ""),
                )
            )
        return keys

    def annotation_skip_keys(self) -> set[tuple[str, str, str]]:
        """Keys already completed: (model, access_mode, task_id)."""
        keys: set[tuple[str, str, str]] = set()
        for r in self._records["annotation"]:
            model = str(r.get("model") or (r.get("extra") or {}).get("model") or "")
            keys.add(
                (
                    model,
                    str(r.get("access_mode") or ""),
                    str(r.get("task_id") or ""),
                )
            )
        return keys
