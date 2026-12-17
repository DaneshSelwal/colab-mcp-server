"""Exercise public tool discovery over a real local MCP transport with no sign-in."""

import asyncio
import re
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.mark.asyncio
async def test_stdio_registry_and_idle_status():
    page = (Path(__file__).resolve().parents[1] / "docs/index.html").read_text()
    expected = set(re.findall(r"<dt>([a-z_]+)</dt>", page))
    server = StdioServerParameters(
        command=sys.executable, args=["-c", "from colab_mcp import main; main()"]
    )
    async with asyncio.timeout(45):
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == expected
            result = await session.call_tool("colab_status", {})
            assert not result.isError
            assert result.structuredContent["direct"]["assigned"] is False
            assert result.structuredContent["tabs"] == {"main": False}
