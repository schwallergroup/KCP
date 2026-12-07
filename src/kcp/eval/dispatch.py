"""In-process tool dispatcher for the evaluation harness."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from kcp.errors import err
from kcp.manifest import Cartridge, load_cartridge
from kcp.server import ACCESS_MODE_TOOLS, tools_for_access_mode
from kcp.store import KcpStore
from kcp.tool_descriptions import TOOL_DESCRIPTIONS
from kcp.tools.describe import manifest_payload
from kcp.tools.flat_search import flat_search as run_flat_search
from kcp.tools.graph_query import (
    DEFAULT_RESULT_CAP,
    DEFAULT_TIMEOUT_S,
)
from kcp.tools.graph_query import (
    graph_query as run_graph_query,
)
from kcp.tools.reason import reason as run_reason
from kcp.tools.search import Embedder
from kcp.tools.search import semantic_search as run_semantic_search
from kcp.tools.structure import structure_op as run_structure_op
from kcp.tools.write import (
    assert_knowledge as run_assert,
)
from kcp.tools.write import (
    provenance_query as run_provenance_query,
)
from kcp.tools.write import (
    retract as run_retract,
)
from kcp.tools.write import (
    validate as run_validate,
)

Clock = Callable[[], str]


class ToolDispatcher:
    """Callable registry of KCP tools bound to a cartridge/store/access_mode."""

    def __init__(
        self,
        cartridge: str | Path | Cartridge,
        *,
        access_mode: str | None = None,
        tools: Sequence[str] | None = None,
        store: KcpStore | None = None,
        embedder: Embedder | None = None,
        clock: Clock | None = None,
        session_id: str = "eval",
        graph_query_timeout_s: float = DEFAULT_TIMEOUT_S,
        graph_query_result_cap: int = DEFAULT_RESULT_CAP,
    ) -> None:
        if access_mode is not None:
            tool_names = tools_for_access_mode(access_mode)
        elif tools is not None:
            tool_names = tuple(tools)
        else:
            tool_names = ACCESS_MODE_TOOLS["cartridge_build"]

        if isinstance(cartridge, Cartridge):
            loaded = cartridge
        else:
            loaded = load_cartridge(cartridge)

        self.cartridge = loaded
        self.store = store or KcpStore.from_cartridge(loaded)
        self.access_mode = access_mode
        self.session_id = session_id
        self.embedder = embedder
        self.clock = clock
        self.graph_query_timeout_s = graph_query_timeout_s
        self.graph_query_result_cap = graph_query_result_cap
        self._allowed = frozenset(tool_names)
        self._handlers = self._build_handlers()

    @property
    def tool_names(self) -> frozenset[str]:
        return self._allowed

    def _build_handlers(self) -> dict[str, Callable[..., dict[str, Any]]]:
        handlers: dict[str, Callable[..., dict[str, Any]]] = {}

        if "get_manifest" in self._allowed:

            def get_manifest() -> dict[str, Any]:
                return {
                    "ok": True,
                    "data": manifest_payload(self.cartridge, self.store),
                }

            handlers["get_manifest"] = get_manifest

        if "get_summary" in self._allowed:

            def get_summary() -> dict[str, Any]:
                text = self.cartridge.summary_path.read_text(encoding="utf-8")
                return {"ok": True, "data": text}

            handlers["get_summary"] = get_summary

        if "graph_query" in self._allowed:

            def graph_query(sparql: str) -> dict[str, Any]:
                return run_graph_query(
                    self.store,
                    sparql,
                    timeout_s=self.graph_query_timeout_s,
                    result_cap=self.graph_query_result_cap,
                )

            handlers["graph_query"] = graph_query

        if "semantic_search" in self._allowed:

            def semantic_search(query: str, k: int = 10) -> dict[str, Any]:
                return run_semantic_search(self.store, query, k=k, embedder=self.embedder)

            handlers["semantic_search"] = semantic_search

        if "flat_search" in self._allowed:

            def flat_search(query: str, k: int = 10) -> dict[str, Any]:
                return run_flat_search(self.store, query, k=k, embedder=self.embedder)

            handlers["flat_search"] = flat_search

        if "structure_op" in self._allowed:

            def structure_op(op: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
                return run_structure_op(op, args)

            handlers["structure_op"] = structure_op

        if "reason" in self._allowed:

            def reason(op: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
                return run_reason(self.store, self.cartridge, op, args)

            handlers["reason"] = reason

        if "assert" in self._allowed:

            def assert_tool(
                triples: list[Any],
                rationale: str,
                confidence: float,
                derived_from: list[str] | None = None,
            ) -> dict[str, Any]:
                return run_assert(
                    self.store,
                    self.cartridge,
                    triples,
                    rationale,
                    confidence,
                    derived_from=derived_from,
                    session_id=self.session_id,
                    clock=self.clock,
                )

            handlers["assert"] = assert_tool

        if "validate" in self._allowed:

            def validate_tool(
                statement_ids: list[str] | None = None,
            ) -> dict[str, Any]:
                return run_validate(self.store, self.cartridge, statement_ids)

            handlers["validate"] = validate_tool

        if "retract" in self._allowed:

            def retract_tool(statement_ids: list[str]) -> dict[str, Any]:
                return run_retract(self.store, statement_ids)

            handlers["retract"] = retract_tool

        if "provenance_query" in self._allowed:

            def provenance_query_tool(iri: str) -> dict[str, Any]:
                return run_provenance_query(self.store, iri)

            handlers["provenance_query"] = provenance_query_tool

        return handlers

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a tool by name with kwargs; always returns an envelope."""
        if name not in self._allowed:
            return err(
                "tool_not_available",
                f"tool {name!r} is not registered for this dispatcher (access_mode={self.access_mode!r})",
            )
        handler = self._handlers.get(name)
        if handler is None:
            return err("internal", f"no handler for tool {name!r}")
        try:
            return handler(**dict(args or {}))
        except TypeError as exc:
            return err("bad_request", f"invalid args for {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            return err("internal", str(exc))

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """OpenAI-compatible tool schemas for the live agent loop."""
        schemas: list[dict[str, Any]] = []
        for name in sorted(self._allowed):
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": _TOOL_DESCRIPTIONS.get(name, name),
                        "parameters": _TOOL_PARAMETERS.get(
                            name,
                            {"type": "object", "properties": {}},
                        ),
                    },
                }
            )
        return schemas


_TOOL_DESCRIPTIONS = TOOL_DESCRIPTIONS

_TOOL_PARAMETERS: dict[str, dict[str, Any]] = {
    "get_manifest": {"type": "object", "properties": {}},
    "get_summary": {"type": "object", "properties": {}},
    "graph_query": {
        "type": "object",
        "properties": {"sparql": {"type": "string"}},
        "required": ["sparql"],
    },
    "semantic_search": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer"},
        },
        "required": ["query"],
    },
    "flat_search": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer"},
        },
        "required": ["query"],
    },
    "structure_op": {
        "type": "object",
        "properties": {
            "op": {"type": "string"},
            "args": {"type": "object"},
        },
        "required": ["op"],
    },
    "reason": {
        "type": "object",
        "properties": {
            "op": {"type": "string"},
            "args": {"type": "object"},
        },
        "required": ["op"],
    },
    "assert": {
        "type": "object",
        "properties": {
            "triples": {"type": "array"},
            "rationale": {"type": "string"},
            "confidence": {"type": "number"},
            "derived_from": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["triples", "rationale", "confidence"],
    },
    "validate": {
        "type": "object",
        "properties": {
            "statement_ids": {"type": "array", "items": {"type": "string"}},
        },
    },
    "retract": {
        "type": "object",
        "properties": {
            "statement_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["statement_ids"],
    },
    "provenance_query": {
        "type": "object",
        "properties": {"iri": {"type": "string"}},
        "required": ["iri"],
    },
}
