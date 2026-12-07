"""Tests for access_mode tool registration."""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp.client import Client

from kcp.server import ACCESS_MODE_TOOLS, create_server


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected", sorted(ACCESS_MODE_TOOLS.items()))
async def test_list_tools_matches_access_mode(mini_test_path: Path, mode: str, expected: tuple[str, ...]) -> None:
    server = create_server(mini_test_path, access_mode=mode)
    async with Client(server) as client:
        listed = await client.list_tools()
        tools = listed.tools if hasattr(listed, "tools") else listed
        names = frozenset(t.name for t in tools)
        assert names == frozenset(expected)
