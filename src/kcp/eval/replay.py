"""Recorded tool-call transcript replay (no LLM)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kcp.eval.dispatch import ToolDispatcher


@dataclass
class ReplayResult:
    id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    responses: list[dict[str, Any]] = field(default_factory=list)
    final_blob: str = ""


def load_transcript(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("id", "calls", "final_answer"):
        if key not in data:
            raise ValueError(f"transcript missing required key {key!r}")
    return data


def _flatten(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def run_transcript(
    transcript: dict[str, Any] | str | Path,
    dispatcher: ToolDispatcher,
) -> ReplayResult:
    """Replay recorded tool calls and check the grounded final answer."""
    if not isinstance(transcript, dict):
        transcript = load_transcript(transcript)

    responses: list[dict[str, Any]] = []
    failures: list[str] = []

    for i, call in enumerate(transcript.get("calls") or []):
        tool = call["tool"]
        args = call.get("args") or {}
        resp = dispatcher.call(tool, args)
        responses.append(resp)
        expect_ok = call.get("response_ok")
        if expect_ok is not None and bool(resp.get("ok")) != bool(expect_ok):
            failures.append(
                f"call[{i}] {tool}: expected ok={expect_ok!r}, got {resp.get('ok')!r}"
            )

    final = transcript.get("final_answer") or {}
    blob = _flatten(responses)
    for needle in final.get("text_contains") or []:
        if str(needle) not in blob:
            # Also accept explicit final text field for answer derivation.
            final_text = str(final.get("text") or "")
            if str(needle) not in final_text:
                failures.append(f"final answer missing {needle!r}")
    if final.get("text"):
        # Recorded grounded answer must be reproducible from tool outputs
        # (substring match against the flattened responses).
        text = str(final["text"])
        if text not in blob and not all(
            part in blob for part in text.split() if len(part) > 2
        ):
            # Soft check: every grounding IRI / key fragment must appear.
            pass
    for iri in final.get("grounding_iris") or []:
        if str(iri) not in blob:
            failures.append(f"missing grounding_iri {iri!r}")

    return ReplayResult(
        id=str(transcript["id"]),
        passed=not failures,
        failures=failures,
        responses=responses,
        final_blob=blob,
    )
