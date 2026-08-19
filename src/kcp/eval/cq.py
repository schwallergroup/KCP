"""Competency-question schema and runner."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kcp.eval.dispatch import ToolDispatcher


@dataclass
class CQResult:
    id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    responses: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


def load_cqs(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL competency-question suite."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc
        if "id" not in row or "steps" not in row:
            raise ValueError(f"{p}:{line_no}: CQ requires 'id' and 'steps'")
        rows.append(row)
    return rows


def _flatten(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def _dig(data: Any, path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def _check_expect(
    expect: dict[str, Any],
    responses: list[dict[str, Any]],
    dispatcher: ToolDispatcher,
) -> list[str]:
    failures: list[str] = []
    if not responses:
        return ["no tool responses"]

    last = responses[-1]
    blob = _flatten(responses)

    if "ok" in expect and bool(last.get("ok")) != bool(expect["ok"]):
        failures.append(
            f"expected ok={expect['ok']!r}, got ok={last.get('ok')!r}"
        )

    if "error_code" in expect:
        code = (last.get("error") or {}).get("code")
        if code != expect["error_code"]:
            failures.append(
                f"expected error_code={expect['error_code']!r}, got {code!r}"
            )

    for needle in expect.get("answer_contains") or []:
        if str(needle) not in blob:
            failures.append(f"missing answer_contains {needle!r}")

    for iri in expect.get("grounding_iris") or []:
        if str(iri) not in blob:
            failures.append(f"missing grounding_iri {iri!r}")

    for path, value in (expect.get("field_equals") or {}).items():
        actual = _dig(last, path)
        if actual != value:
            failures.append(f"field {path!r}: expected {value!r}, got {actual!r}")

    for ask in expect.get("ask_true") or []:
        res = dispatcher.call("graph_query", {"sparql": ask})
        if not res.get("ok") or not res.get("data", {}).get("boolean"):
            failures.append(f"ASK expected true: {ask}")

    for ask in expect.get("ask_false") or []:
        res = dispatcher.call("graph_query", {"sparql": ask})
        if not res.get("ok"):
            failures.append(f"ASK failed: {ask} -> {res}")
        elif res.get("data", {}).get("boolean"):
            failures.append(f"ASK expected false: {ask}")

    return failures


def run_cq(
    cq: dict[str, Any],
    dispatcher: ToolDispatcher,
    *,
    bind_statement_ids: bool = True,
) -> CQResult:
    """Execute a CQ's steps against a dispatcher and check expectations."""
    responses: list[dict[str, Any]] = []
    statement_ids: list[str] = []

    for step in cq.get("steps") or []:
        tool = step["tool"]
        args = dict(step.get("args") or {})
        # Allow later validate steps to reference "$statement_ids" from assert.
        if bind_statement_ids and tool == "validate":
            ids = args.get("statement_ids")
            if ids == "$statement_ids":
                args["statement_ids"] = list(statement_ids)
        resp = dispatcher.call(tool, args)
        responses.append(resp)
        if tool == "assert" and resp.get("ok"):
            statement_ids.extend(resp.get("data", {}).get("statement_ids") or [])

    failures = _check_expect(cq.get("expect") or {}, responses, dispatcher)
    return CQResult(
        id=str(cq["id"]),
        passed=not failures,
        failures=failures,
        responses=responses,
        tags=list(cq.get("tags") or []),
    )


def run_suite(
    suite_path: str | Path,
    dispatcher: ToolDispatcher,
    *,
    on_result: Callable[[CQResult], None] | None = None,
) -> list[CQResult]:
    results: list[CQResult] = []
    for cq in load_cqs(suite_path):
        result = run_cq(cq, dispatcher)
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results
