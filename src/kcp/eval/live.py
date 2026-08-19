"""Live agent loop and A×B×C factorial driver."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from kcp.eval.backbone import (
    Backbone,
    BackboneResponse,
    parse_final_answer,
    system_prompt,
)
from kcp.eval.dispatch import ToolDispatcher
from kcp.eval.metrics import TaskRecord
from kcp.eval.paths import cartridge_path, tasks_dir
from kcp.eval.scoring import canonical_grounding_iri, score_task as _score_task_impl, validate_task
from kcp.server import ACCESS_MODE_TOOLS

# Nudge a tool-happy model to commit to an answer once its step budget is spent,
# rather than recording an empty max_steps_exceeded (mirrors the cartridge baseline).
_FORCE_FINAL = (
    "Step budget exhausted. Answer the question now from what you already have, "
    'as JSON: {"final_answer": "...", "grounding_iris": ["..."]}.'
)


def load_tasks(path: str | Path, *, validate: bool = True) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        row = json.loads(text)
        if validate:
            validate_task(row)
        rows.append(row)
    return rows


def _score_task(
    task: dict[str, Any],
    final: dict[str, Any] | None,
    *,
    tool_calls: int,
    tokens_in: int,
    tokens_out: int,
    domain: str,
    access_mode: str,
    backbone_policy: str,
    subject_exists=None,
    extra: dict[str, Any] | None = None,
) -> TaskRecord:
    return _score_task_impl(
        task,
        final,
        tool_calls=tool_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        domain=domain,
        access_mode=access_mode,
        backbone_policy=backbone_policy,
        subject_exists=subject_exists,
        extra=extra,
    )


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
    """Run one task through the tool-using agent loop."""
    import time

    t_wall0 = time.perf_counter()
    system = system_prompt(backbone_policy, access_mode)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": str(task["question"])},
    ]
    tools = dispatcher.openai_tool_schemas()
    tokens_in = 0
    tokens_out = 0
    n_calls = 0
    tool_latency: dict[str, list[float]] = {}
    tool_trace: list[dict[str, Any]] = []
    meta_extra: dict[str, Any] = {
        "expect": task.get("expect") or {},
        "reasoning": getattr(backbone, "reasoning", "off"),
        # Ordered per-item tool trace + coarse strategy flags. Flags are updated
        # in place as calls happen, so every return path reports them.
        "tool_trace": tool_trace,
        "used_reason": False,
        "used_graph_query": False,
        "used_hierarchy_path": False,
    }

    try:
        for _ in range(max_steps):
            resp: BackboneResponse = backbone.complete(
                messages, tools if tools else None
            )
            tokens_in += resp.tokens_in
            tokens_out += resp.tokens_out
            meta_extra["native_tools_used"] = resp.native_tools_used
            if resp.fallback_reason:
                meta_extra["fallback_reason"] = resp.fallback_reason
            meta_extra["retry_count"] = resp.retry_count
            meta_extra["latency_s"] = float(
                meta_extra.get("latency_s", 0.0)
            ) + float(resp.latency_s or 0.0)

            tool_calls = [
                tc
                for tc in resp.tool_calls
                if isinstance(tc.get("name"), str) and tc["name"].strip()
            ]
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["arguments"]),
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                for tc in tool_calls:
                    n_calls += 1
                    t_tool0 = time.perf_counter()
                    result = dispatcher.call(tc["name"], tc["arguments"])
                    dt = time.perf_counter() - t_tool0
                    tool_latency.setdefault(tc["name"], []).append(dt)
                    args = tc.get("arguments") or {}
                    op = args.get("op") if isinstance(args, dict) else None
                    outcome_ok = bool(
                        isinstance(result, dict) and result.get("ok", True)
                    )
                    tool_trace.append(
                        {
                            "step": n_calls,
                            "tool": tc["name"],
                            "args": args,
                            "ok": outcome_ok,
                            "error": (
                                (result.get("error") or {}).get("code")
                                if isinstance(result, dict) and not outcome_ok
                                else None
                            ),
                        }
                    )
                    if tc["name"] == "graph_query":
                        meta_extra["used_graph_query"] = True
                    if tc["name"] == "reason":
                        meta_extra["used_reason"] = True
                        if op == "hierarchy_path":
                            meta_extra["used_hierarchy_path"] = True
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result, default=str),
                        }
                    )
                continue

            final = parse_final_answer(resp.content)

            def _subject_exists(iri: str) -> bool:
                candidates = {iri, canonical_grounding_iri(iri)}
                for candidate in candidates:
                    if not candidate.startswith("http"):
                        continue
                    try:
                        ask = (
                            "ASK { GRAPH ?g { <%s> ?p ?o } }"
                            % candidate.replace(">", "\\>")
                        )
                        result = dispatcher.store.query(ask)
                        if result.boolean:
                            return True
                    except Exception:  # noqa: BLE001
                        continue
                return False

            meta_extra["wall_clock_s"] = time.perf_counter() - t_wall0
            meta_extra["tool_latency_s"] = {
                k: sum(v) for k, v in tool_latency.items()
            }
            return _score_task(
                task,
                final,
                tool_calls=n_calls,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                domain=domain,
                access_mode=access_mode,
                backbone_policy=backbone_policy,
                subject_exists=_subject_exists,
                extra=meta_extra,
            )
    except Exception as exc:  # noqa: BLE001
        return TaskRecord(
            task_id=str(task["id"]),
            domain=domain,
            access_mode=access_mode,
            backbone_policy=backbone_policy,
            tags=list(task.get("tags") or []),
            correct=False,
            grounded=False,
            claimed_without_iri=1,
            tool_calls=n_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            error=f"agent_error: {exc}",
            extra={
                **meta_extra,
                "wall_clock_s": time.perf_counter() - t_wall0,
                "tool_latency_s": {k: sum(v) for k, v in tool_latency.items()},
            },
        )

    # Budget spent on tools without a final answer: one forced no-tools
    # completion to extract the answer the model already has.
    def _subject_exists_final(iri: str) -> bool:
        for candidate in {iri, canonical_grounding_iri(iri)}:
            if not candidate.startswith("http"):
                continue
            try:
                ask = "ASK { GRAPH ?g { <%s> ?p ?o } }" % candidate.replace(">", "\\>")
                if dispatcher.store.query(ask).boolean:
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    try:
        messages.append({"role": "user", "content": _FORCE_FINAL})
        resp = backbone.complete(messages, None)
        tokens_in += resp.tokens_in
        tokens_out += resp.tokens_out
        meta_extra["latency_s"] = float(meta_extra.get("latency_s", 0.0)) + float(
            resp.latency_s or 0.0
        )
        meta_extra["forced_final"] = True
        parsed = parse_final_answer(resp.content) or {}
        answer_text = str(parsed.get("final_answer") or resp.content or "").strip()
        if answer_text:
            meta_extra["wall_clock_s"] = time.perf_counter() - t_wall0
            meta_extra["tool_latency_s"] = {k: sum(v) for k, v in tool_latency.items()}
            return _score_task(
                task,
                {"final_answer": answer_text,
                 "grounding_iris": parsed.get("grounding_iris") or []},
                tool_calls=n_calls,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                domain=domain,
                access_mode=access_mode,
                backbone_policy=backbone_policy,
                subject_exists=_subject_exists_final,
                extra=meta_extra,
            )
    except Exception:  # noqa: BLE001
        pass

    return TaskRecord(
        task_id=str(task["id"]),
        domain=domain,
        access_mode=access_mode,
        backbone_policy=backbone_policy,
        tags=list(task.get("tags") or []),
        correct=False,
        grounded=False,
        claimed_without_iri=1,
        tool_calls=n_calls,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        error="max_steps_exceeded",
        extra={
            **meta_extra,
            "wall_clock_s": time.perf_counter() - t_wall0,
            "tool_latency_s": {k: sum(v) for k, v in tool_latency.items()},
        },
    )


def factorial_cell_key(
    *,
    model: str,
    access_mode: str,
    domain: str,
    backbone_policy: str,
    task_id: str,
    reasoning: str = "off",
) -> tuple[str, str, str, str, str, str]:
    return (model, access_mode, domain, backbone_policy, reasoning, task_id)


def parse_domains_arg(specs: Sequence[str] | None) -> list[tuple[str, str]] | None:
    """Parse ``domain:cartridge`` CLI specs into (domain, cartridge) pairs."""
    if not specs:
        return None
    out: list[tuple[str, str]] = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(
                f"domain spec {spec!r} must be domain:cartridge_id "
                "(e.g. biomed:chebi-mini)"
            )
        domain, cart = spec.split(":", 1)
        domain, cart = domain.strip(), cart.strip()
        if not domain or not cart:
            raise ValueError(f"invalid domain spec {spec!r}")
        out.append((domain, cart))
    return out


def default_factorial_domains() -> list[tuple[str, str]]:
    """Textbook + biomed; add reactions/rxno-core only when tasks.jsonl exists.

    ``rxclass:rxclass-core`` is opt-in via ``--domain`` after gold is promoted.
    Do not auto-add it here.
    """
    domains: list[tuple[str, str]] = [
        ("textbook", "textbook-chem"),
        ("biomed", "chebi-mini"),
    ]
    rxno = Path(cartridge_path("rxno-core"))
    rx_tasks = tasks_dir("reactions") / "tasks.jsonl"
    if (
        rxno.is_dir()
        and (rxno / "manifest.json").is_file()
        and rx_tasks.is_file()
    ):
        domains.append(("reactions", "rxno-core"))
    return domains


def run_factorial(
    *,
    backbone: Backbone,
    domains: Sequence[tuple[str, str]] | None = None,
    access_modes: Sequence[str] | None = None,
    policies: Sequence[str] = ("direct", "cot"),
    reasoning_levels: Sequence[str] | None = None,
    task_limit: int | None = None,
    embedder=None,
    clock=None,
    max_steps: int = 8,
    model: str | None = None,
    on_record: Callable[[TaskRecord], None] | None = None,
    skip_keys: set[tuple] | None = None,
    tasks_by_domain: dict[str, list[dict[str, Any]]] | None = None,
) -> list[TaskRecord]:
    """
    Run A×B×C factorial (policy × access × domain), with optional reasoning.

    domains: list of (domain_key, cartridge_id), default textbook + biomed
    (+ reactions when rxno-core is present).
    ``tasks_by_domain`` overrides loading ``evals/tasks/<domain>/tasks.jsonl``.
    Invokes ``on_record`` after each individual task (incremental flush).
    ``skip_keys`` entries are
    (model, access_mode, domain, policy, reasoning, task_id) or the legacy
    5-tuple without reasoning (treated as reasoning=off).
    """
    from kcp.eval.backbone import model_supports_reasoning

    if domains is None:
        domains = default_factorial_domains()
    if access_modes is None:
        access_modes = tuple(ACCESS_MODE_TOOLS.keys())
    if reasoning_levels is None:
        if model and model_supports_reasoning(model):
            reasoning_levels = ("off", "on")
        else:
            reasoning_levels = ("off",)

    records: list[TaskRecord] = []
    for domain_key, cart_id in domains:
        if tasks_by_domain is not None and domain_key in tasks_by_domain:
            tasks = list(tasks_by_domain[domain_key])
        else:
            task_file = tasks_dir(domain_key) / "tasks.jsonl"
            if not task_file.is_file():
                continue
            tasks = load_tasks(task_file)
        if task_limit is not None:
            tasks = tasks[:task_limit]
        for policy in policies:
            for reasoning in reasoning_levels:
                if hasattr(backbone, "reasoning"):
                    backbone.reasoning = reasoning  # type: ignore[attr-defined]
                for mode in access_modes:
                    for task in tasks:
                        key6 = factorial_cell_key(
                            model=model or "",
                            access_mode=mode,
                            domain=domain_key,
                            backbone_policy=policy,
                            task_id=str(task["id"]),
                            reasoning=reasoning,
                        )
                        key5 = key6[:4] + (key6[5],)
                        if skip_keys and (key6 in skip_keys or key5 in skip_keys):
                            continue
                        dispatcher = ToolDispatcher(
                            cartridge_path(cart_id),
                            access_mode=mode,
                            embedder=embedder,
                            clock=clock,
                            session_id=f"live-{domain_key}-{mode}",
                        )
                        rec = run_agent_task(
                            task,
                            dispatcher,
                            backbone,
                            backbone_policy=policy,
                            domain=domain_key,
                            access_mode=mode,
                            max_steps=max_steps,
                        )
                        rec.extra = {
                            **dict(rec.extra or {}),
                            "model": model,
                            "reasoning": reasoning,
                        }
                        records.append(rec)
                        if on_record is not None:
                            on_record(rec)
    return records
