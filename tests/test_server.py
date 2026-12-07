"""Tests for Server discovery tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mcp.client import Client

from kcp.server import create_server


@pytest.mark.asyncio
async def test_list_tools_and_get_manifest_round_trip(mini_test_path: Path) -> None:
    """Protocol-level test: in-process MCP session (Client ↔ MCPServer)."""
    server = create_server(mini_test_path, tools=("get_manifest", "get_summary"))

    async with Client(server) as client:
        listed = await client.list_tools()
        tools = listed.tools if hasattr(listed, "tools") else listed
        names = sorted(t.name for t in tools)
        assert names == ["get_manifest", "get_summary"]

        result = await client.call_tool("get_manifest", {})
        assert result.is_error is False
        # Prefer structured content when present; else parse text JSON.
        if result.structured_content is not None:
            payload = result.structured_content
        else:
            text = result.content[0].text
            payload = json.loads(text)

        assert payload["ok"] is True
        assert payload["data"]["id"] == "mini-test"
        assert payload["data"]["version"] == "0.1.0"
        assert "knowledge_building_contract" in payload["data"]
