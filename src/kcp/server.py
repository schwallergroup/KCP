"""MCP Server and Access Mode

FastMCP/MCPServer entrypoint. Registers tools according to an explicit
tool list or an `access_mode` ablation preset.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from kcp.manifest import Cartridge, load_cartridge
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

DISCOVERY_TOOLS = ("get_manifest", "get_summary")
DEFAULT_TOOLS = ("get_manifest", "get_summary", "graph_query")
READ_TOOLS = (
    "get_manifest",
    "get_summary",
    "graph_query",
    "semantic_search",
    "structure_op",
    "reason",
)

ACCESS_MODE_TOOLS: dict[str, tuple[str, ...]] = {
    "closed_book": (),
    "flat_rag": ("flat_search",),
    "cartridge": (
        "get_manifest",
        "get_summary",
        "semantic_search",
        "graph_query",
    ),
    "cartridge_reason": (
        "get_manifest",
        "get_summary",
        "semantic_search",
        "graph_query",
        "structure_op",
        "reason",
    ),
    "cartridge_build": (
        "get_manifest",
        "get_summary",
        "semantic_search",
        "graph_query",
        "structure_op",
        "reason",
        "assert",
        "validate",
        "retract",
        "provenance_query",
    ),
}


def tools_for_access_mode(mode: str) -> tuple[str, ...]:
    if mode not in ACCESS_MODE_TOOLS:
        raise ValueError(f"unknown access_mode: {mode!r}")
    return ACCESS_MODE_TOOLS[mode]


def create_server(
    cartridge: str | Path | Cartridge,
    *,
    tools: Sequence[str] | None = None,
    access_mode: str | None = None,
    store: KcpStore | None = None,
    graph_query_timeout_s: float = DEFAULT_TIMEOUT_S,
    graph_query_result_cap: int = DEFAULT_RESULT_CAP,
    embedder: Embedder | None = None,
    clock: Callable[[], str] | None = None,
    session_id: str = "test",
) -> MCPServer:
    """Build an MCPServer with the requested tool set or access_mode."""
    if access_mode is not None:
        tool_names = tools_for_access_mode(access_mode)
    elif tools is not None:
        tool_names = tuple(tools)
    else:
        tool_names = DEFAULT_TOOLS

    if isinstance(cartridge, Cartridge):
        loaded = cartridge
    else:
        loaded = load_cartridge(cartridge)

    kstore = store or KcpStore.from_cartridge(loaded)

    server = MCPServer(
        name="kcp",
        instructions="Knowledge Cartridge Protocol server",
    )

    if "get_manifest" in tool_names:

        @server.tool(
            name="get_manifest",
            description=TOOL_DESCRIPTIONS["get_manifest"],
        )
        def get_manifest() -> dict[str, Any]:
            try:
                return {
                    "ok": True,
                    "data": manifest_payload(loaded, kstore),
                }
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": {"code": "internal", "message": str(exc)}}

    if "get_summary" in tool_names:

        @server.tool(
            name="get_summary",
            description=TOOL_DESCRIPTIONS["get_summary"],
        )
        def get_summary() -> dict[str, Any]:
            try:
                text = loaded.summary_path.read_text(encoding="utf-8")
                return {"ok": True, "data": text}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": {"code": "internal", "message": str(exc)}}

    if "graph_query" in tool_names:

        @server.tool(
            name="graph_query",
            description=TOOL_DESCRIPTIONS["graph_query"],
        )
        def graph_query(sparql: str) -> dict[str, Any]:
            return run_graph_query(
                kstore,
                sparql,
                timeout_s=graph_query_timeout_s,
                result_cap=graph_query_result_cap,
            )

    if "semantic_search" in tool_names:

        @server.tool(
            name="semantic_search",
            description=TOOL_DESCRIPTIONS["semantic_search"],
        )
        def semantic_search(query: str, k: int = 10) -> dict[str, Any]:
            return run_semantic_search(kstore, query, k=k, embedder=embedder)

    if "flat_search" in tool_names:

        @server.tool(
            name="flat_search",
            description=TOOL_DESCRIPTIONS["flat_search"],
        )
        def flat_search(query: str, k: int = 10) -> dict[str, Any]:
            return run_flat_search(kstore, query, k=k, embedder=embedder)

    if "structure_op" in tool_names:

        @server.tool(
            name="structure_op",
            description=TOOL_DESCRIPTIONS["structure_op"],
        )
        def structure_op(op: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
            return run_structure_op(op, args)

    if "reason" in tool_names:

        @server.tool(
            name="reason",
            description=TOOL_DESCRIPTIONS["reason"],
        )
        def reason(op: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
            return run_reason(kstore, loaded, op, args)

    if "assert" in tool_names:

        @server.tool(
            name="assert",
            description=TOOL_DESCRIPTIONS["assert"],
        )
        def assert_tool(
            triples: list[Any],
            rationale: str,
            confidence: float,
            derived_from: list[str] | None = None,
        ) -> dict[str, Any]:
            return run_assert(
                kstore,
                loaded,
                triples,
                rationale,
                confidence,
                derived_from=derived_from,
                session_id=session_id,
                clock=clock,
            )

    if "validate" in tool_names:

        @server.tool(
            name="validate",
            description=TOOL_DESCRIPTIONS["validate"],
        )
        def validate_tool(statement_ids: list[str] | None = None) -> dict[str, Any]:
            return run_validate(kstore, loaded, statement_ids)

    if "retract" in tool_names:

        @server.tool(
            name="retract",
            description=TOOL_DESCRIPTIONS["retract"],
        )
        def retract_tool(statement_ids: list[str]) -> dict[str, Any]:
            return run_retract(kstore, statement_ids)

    if "provenance_query" in tool_names:

        @server.tool(
            name="provenance_query",
            description=TOOL_DESCRIPTIONS["provenance_query"],
        )
        def provenance_query_tool(iri: str) -> dict[str, Any]:
            return run_provenance_query(kstore, iri)

    server.kcp_cartridge = loaded  # type: ignore[attr-defined]
    server.kcp_store = kstore  # type: ignore[attr-defined]
    server.kcp_access_mode = access_mode  # type: ignore[attr-defined]
    return server


def _tools_for_cli(choice: str) -> tuple[str, ...]:
    if choice == "discovery":
        return DISCOVERY_TOOLS
    if choice == "discovery+graph":
        return DEFAULT_TOOLS
    if choice == "discovery+read":
        return READ_TOOLS
    raise ValueError(f"unknown tools choice: {choice}")


def main(argv: list[str] | None = None) -> None:
    from kcp import __version__

    parser = argparse.ArgumentParser(description="KCP MCP server")
    parser.add_argument("--version", action="version", version=f"kcp {__version__}")
    parser.add_argument(
        "--cartridge",
        default=os.environ.get("KCP_CARTRIDGE", "cartridges/mini-test"),
        help="Path to a cartridge directory (or set KCP_CARTRIDGE)",
    )
    parser.add_argument(
        "--access-mode",
        default=None,
        choices=tuple(ACCESS_MODE_TOOLS.keys()),
        help="Ablation access mode (overrides --tools)",
    )
    parser.add_argument(
        "--tools",
        default="discovery+graph",
        choices=("discovery", "discovery+graph", "discovery+read"),
        help="Legacy tool-set preset (ignored when --access-mode is set)",
    )
    args = parser.parse_args(argv)

    if args.access_mode:
        server = create_server(args.cartridge, access_mode=args.access_mode)
    else:
        server = create_server(args.cartridge, tools=_tools_for_cli(args.tools))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
