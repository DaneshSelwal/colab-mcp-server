"""End-to-end proxy checks against a fake Colab frontend over a real websocket."""

import asyncio
import json

import pytest
import websockets
from mcp.shared.exceptions import McpError

from colab_mcp.session import ColabSessionProxy


async def _fake_frontend(proxy, name, hang_on=None):
    ws = await websockets.connect(
        f"ws://localhost:{proxy.wss.port}",
        origin="https://colab.research.google.com",
        subprotocols=["mcp"],
        additional_headers={"Authorization": f"Bearer {proxy.wss.token}"},
    )
    initialized = False

    async def serve():
        nonlocal initialized
        async for raw in ws:
            msg = json.loads(raw)
            method = msg.get("method")
            if "id" not in msg:
                continue
            if method == "initialize":
                initialized = True
                result = {
                    "protocolVersion": msg["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": name, "version": "0"},
                }
            elif not initialized:
                error = {"code": -32002, "message": "not initialized"}
                await ws.send(
                    json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": error})
                )
                continue
            elif method == "tools/call":
                if msg["params"]["name"] == hang_on:
                    continue
                text = json.dumps({"tab": name})
                result = {"content": [{"type": "text", "text": text}]}
            else:
                result = {"tools": []} if method == "tools/list" else {}
            await ws.send(
                json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result})
            )

    task = asyncio.create_task(serve())
    async with asyncio.timeout(5):
        while not proxy.is_connected():
            await asyncio.sleep(0.02)
    return ws, task


async def _close(ws, task):
    await ws.close()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_closed_tab_fails_in_flight_call_and_reconnects():
    proxy = ColabSessionProxy()
    await proxy.start_proxy_server()
    try:
        ws, task = await _fake_frontend(proxy, "first", hang_on="slow")
        pending = asyncio.create_task(
            proxy.get_connected_client().call_tool("slow", {})
        )
        await asyncio.sleep(0.1)
        await _close(ws, task)
        with pytest.raises(McpError, match="Connection closed"):
            await asyncio.wait_for(pending, 5)
        assert not proxy.is_connected()

        ws, task = await _fake_frontend(proxy, "second")
        result = await asyncio.wait_for(
            proxy.get_connected_client().call_tool("list_cells", {}), 5
        )
        assert json.loads(result.content[0].text) == {"tab": "second"}
        await _close(ws, task)
    finally:
        await proxy.cleanup()
