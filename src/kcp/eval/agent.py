"""Tool-using agent loop: one task, one cartridge, one backbone."""

from __future__ import annotations

import json
import time
from typing import Any

from kcp.eval.backbone import Backbone, BackboneResponse, parse_final_answer, system_prompt
from kcp.eval.dispatch import ToolDispatcher
from kcp.eval.scoring import TaskRecord, canonical_grounding_iri, score_task

# Sent once the step budget is spent, so a tool-happy model commits to an answer
# instead of the run ending with an empty ``max_steps_exceeded`` record.
FORCE_FINAL = (
    "Step budget exhausted. Answer the question now from what you already have, "
    'as JSON: {"final_answer": "...", "grounding_iris": ["..."]}.'
)


def _subject_exists(dispatcher: ToolDispatcher, iri: str) -> bool:
    """True when ``iri`` (or its canonical form) is a subject in any cartridge graph."""
    for candidate in {iri, canonical_grounding_iri(iri)}:
        if not candidate.startswith("http"):
            continue
        ask = "ASK {{ GRAPH ?g {{ <{}> ?p ?o }} }}".format(candidate.replace(">", "\\>"))
        try:
            if dispatcher.store.query(ask).boolean:
                return True
        except Exception:  # noqa: BLE001 - malformed IRIs from the model are expected
            continue
    return False


class _Run:
    """Mutable bookkeeping for one agent run."""

    def __init__(self, backbone: Backbone) -> None:
        self.t0 = time.perf_counter()
        self.tokens_in = 0
        self.tokens_out = 0
        self.n_calls = 0
        self.tool_latency: dict[str, float] = {}
        self.extra: dict[str, Any] = {
            "reasoning": getattr(backbone, "reasoning", "off"),
            "tool_trace": [],
            "used_reason": False,
            "used_graph_query": False,
            "used_hierarchy_path": False,
            "reasoning_steps": [],
            "latency_s": 0.0,
        }

    def account(self, resp: BackboneResponse) -> None:
        self.tokens_in += resp.tokens_in
        self.tokens_out += resp.tokens_out
        self.extra["latency_s"] += float(resp.latency_s or 0.0)
        self.extra["native_tools_used"] = resp.native_tools_used
        self.extra["retry_count"] = resp.retry_count
        if resp.fallback_reason:
            self.extra["fallback_reason"] = resp.fallback_reason
        rc = (resp.reasoning_content or "").strip()
        rt = (resp.reasoning_text or "").strip()
        if rc or rt:
            self.extra["reasoning_steps"].append({"reasoning_content": rc, "reasoning_text": rt})

    def trace_call(self, name: str, args: Any, result: Any, dt: float) -> None:
        self.n_calls += 1
        self.tool_latency[name] = self.tool_latency.get(name, 0.0) + dt
        ok = bool(isinstance(result, dict) and result.get("ok", True))
        error = (result.get("error") or {}).get("code") if isinstance(result, dict) and not ok else None
        self.extra["tool_trace"].append({"step": self.n_calls, "tool": name, "args": args, "ok": ok, "error": error})
        if name == "graph_query":
            self.extra["used_graph_query"] = True
        if name == "reason":
            self.extra["used_reason"] = True
            if isinstance(args, dict) and args.get("op") == "hierarchy_path":
                self.extra["used_hierarchy_path"] = True

    def finish(self) -> dict[str, Any]:
        self.extra["wall_clock_s"] = time.perf_counter() - self.t0
        self.extra["tool_latency_s"] = dict(self.tool_latency)
        return self.extra


def run_agent_task(
    task: dict[str, Any],
    dispatcher: ToolDispatcher,
    backbone: Backbone,
    *,
    backbone_policy: str = "direct",
    domain: str = "",
    access_mode: str = "",
    max_steps: int = 8,
) -> TaskRecord:
    """Run ``task`` through the tool loop and score the final answer.

    The model may call tools for up to ``max_steps`` turns. If it is still calling
    tools when the budget runs out, one extra no-tools turn asks for the answer
    (``extra["forced_final"] = True``).
    """
    run = _Run(backbone)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(backbone_policy, access_mode)},
        {"role": "user", "content": str(task["question"])},
    ]
    tools = dispatcher.openai_tool_schemas() or None

    def scored(final: dict[str, Any] | None) -> TaskRecord:
        return score_task(
            task,
            final,
            tool_calls=run.n_calls,
            tokens_in=run.tokens_in,
            tokens_out=run.tokens_out,
            domain=domain,
            access_mode=access_mode,
            backbone_policy=backbone_policy,
            subject_exists=lambda iri: _subject_exists(dispatcher, iri),
            extra=run.finish(),
        )

    def failed(error: str) -> TaskRecord:
        return TaskRecord(
            task_id=str(task["id"]),
            domain=domain,
            access_mode=access_mode,
            backbone_policy=backbone_policy,
            tags=list(task.get("tags") or []),
            claimed_without_iri=1,
            tool_calls=run.n_calls,
            tokens_in=run.tokens_in,
            tokens_out=run.tokens_out,
            error=error,
            extra=run.finish(),
        )

    try:
        for _ in range(max_steps):
            resp = backbone.complete(messages, tools)
            run.account(resp)
            calls = [tc for tc in resp.tool_calls if isinstance(tc.get("name"), str) and tc["name"].strip()]
            if not calls:
                return scored(parse_final_answer(resp.content))
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                        }
                        for tc in calls
                    ],
                }
            )
            for tc in calls:
                t_tool = time.perf_counter()
                result = dispatcher.call(tc["name"], tc["arguments"])
                run.trace_call(tc["name"], tc.get("arguments") or {}, result, time.perf_counter() - t_tool)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result, default=str),
                    }
                )
    except Exception as exc:  # noqa: BLE001 - recorded on the TaskRecord, never raised
        return failed(f"agent_error: {exc}")

    # Step budget spent on tool calls: one forced no-tools turn.
    try:
        messages.append({"role": "user", "content": FORCE_FINAL})
        resp = backbone.complete(messages, None)
        run.account(resp)
        run.extra["forced_final"] = True
        parsed = parse_final_answer(resp.content) or {}
        answer = str(parsed.get("final_answer") or resp.content or "").strip()
        if answer:
            return scored({"final_answer": answer, "grounding_iris": parsed.get("grounding_iris") or []})
    except Exception:  # noqa: BLE001, S110 - fall through to max_steps_exceeded
        pass
    return failed("max_steps_exceeded")
