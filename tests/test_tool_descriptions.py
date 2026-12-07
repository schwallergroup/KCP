"""Tool descriptions are prompt surface: they must stay usable and in sync.

The eval dispatcher and the MCP server are two front doors onto the same tools.
When their descriptions drift, the evaluated cartridge is not the served one.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp.client import Client

from kcp.eval.dispatch import ToolDispatcher
from kcp.server import ACCESS_MODE_TOOLS, create_server
from kcp.tool_descriptions import TOOL_DESCRIPTIONS


def test_every_registered_tool_has_a_description() -> None:
    every_tool = {name for names in ACCESS_MODE_TOOLS.values() for name in names}
    assert every_tool <= set(TOOL_DESCRIPTIONS)


def test_dispatcher_schemas_use_the_shared_descriptions(mini_test_path: Path) -> None:
    dispatcher = ToolDispatcher(mini_test_path, access_mode="cartridge_build")
    for schema in dispatcher.openai_tool_schemas():
        fn = schema["function"]
        assert fn["description"] == TOOL_DESCRIPTIONS[fn["name"]]


@pytest.mark.asyncio
async def test_served_descriptions_match_evaluated_descriptions(
    mini_test_path: Path,
) -> None:
    server = create_server(mini_test_path, access_mode="cartridge_build")
    async with Client(server) as client:
        listed = await client.list_tools()
        tools = listed.tools if hasattr(listed, "tools") else listed
        for tool in tools:
            assert tool.description == TOOL_DESCRIPTIONS[tool.name]


def test_retrieval_tools_tell_the_model_what_comes_back() -> None:
    """A name alone gives a model no reason to call anything."""
    search = TOOL_DESCRIPTIONS["semantic_search"]
    assert "label" in search and "smiles" in search
    # The scored answer is the cartridge's own wording, so say so here too.
    assert "quote it exactly" in search
    # Models paraphrase a quoted structure into descriptive words and never
    # find the entity, though the string itself is indexed and hits first.
    assert "verbatim" in search
    assert "SMIRKS" in search

    graph = TOOL_DESCRIPTIONS["graph_query"]
    # A model cannot write SPARQL against an unknown ontology without a shape
    # to copy and somewhere to get real predicate IRIs.
    assert "SELECT" in graph
    assert "get_manifest" in graph
    assert "semantic_search" in graph
