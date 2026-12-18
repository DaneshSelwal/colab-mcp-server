# Copyright 2026 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from fastmcp import Client, FastMCP
from fastmcp.client.transports import ClientTransport
from fastmcp.dependencies import CurrentContext
from fastmcp.server.context import Context
from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.server.middleware.tool_injection import ToolInjectionMiddleware
from fastmcp.server.proxy import FastMCPProxy
from fastmcp.tools.tool import Tool, ToolResult
from mcp.client.session import ClientSession
from mcp.types import TextContent

from colab_mcp.websocket_server import (
    COLAB,
    COLAB_ALT_DOMAIN,
    SCRATCH_PATH,
    ColabWebSocketServer,
)

UI_CONNECTION_TIMEOUT = 60.0  # secs

FE_CONNECTED_KEY = "fe_connected"
PROXY_TOKEN_KEY = "proxy_token"
PROXY_PORT_KEY = "proxy_port"
INJECTED_TOOL_NAME = "open_colab_browser_connection"


class ColabTransport(ClientTransport):
    def __init__(self, wss: ColabWebSocketServer):
        self.wss = wss

    @contextlib.asynccontextmanager
    async def connect_session(self, **session_kwargs) -> AsyncIterator[ClientSession]:
        async with ClientSession(
            self.wss.read_stream, self.wss.write_stream, **session_kwargs
        ) as session:
            yield session

    def __repr__(self) -> str:
        return "<ColabSessionProxyTransport>"


class ColabProxyClient:
    """Keeps one MCP client session per browser connection.

    A reloaded or reopened tab starts a new MCP server, so every connection
    gets a fresh session and initialize handshake.
    """

    def __init__(self, wss: ColabWebSocketServer):
        self.wss = wss
        self.stubbed_mcp_client = Client(FastMCP())
        self.proxy_mcp_client: Client | None = None
        self.ready = asyncio.Event()
        self._bound_connection: asyncio.Event | None = None
        self._start_task = None

    def is_connected(self):
        return (
            self.wss.connection_live.is_set()
            and self.proxy_mcp_client is not None
            and self._bound_connection is self.wss.connection_closed
            and not self._bound_connection.is_set()
        )

    async def await_proxy_connection(self):
        with contextlib.suppress(asyncio.TimeoutError):
            async with asyncio.timeout(UI_CONNECTION_TIMEOUT):
                while not self.is_connected():
                    self.ready.clear()
                    await self.ready.wait()

    def client_factory(self):
        if self.is_connected():
            return self.proxy_mcp_client
        # return a client mapped to a stubbed mcp server if there is no session proxy
        return self.stubbed_mcp_client

    async def _serve_connection(self):
        closed = self.wss.connection_closed
        try:
            async with Client(ColabTransport(self.wss)) as client:
                self.proxy_mcp_client = client
                self._bound_connection = closed
                self.ready.set()
                await closed.wait()
        except Exception as exc:
            logging.warning(f"Colab frontend session failed: {exc!r}")
        finally:
            self.proxy_mcp_client = None
            self._bound_connection = None
        # A failed handshake must not spin: wait for this connection to end.
        await closed.wait()

    async def _start_proxy_client(self):
        while True:
            await self.wss.connection_live.wait()
            await self._serve_connection()

    async def __aenter__(self):
        self._start_task = asyncio.create_task(self._start_proxy_client())
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._start_task:
            self._start_task.cancel()
            await asyncio.gather(self._start_task, return_exceptions=True)


class ColabProxyMiddleware(Middleware):
    def __init__(self, proxy_client: ColabProxyClient):
        self.proxy_client = proxy_client
        self.last_message_connected = self.proxy_client.is_connected()

    async def on_message(self, context: MiddlewareContext, call_next):
        """
        Check for a change to Colab session connectivity on any communication with this MCP server and
        notify the client when the connectivity status has changed.
        """
        context.fastmcp_context.set_state(
            FE_CONNECTED_KEY, self.proxy_client.is_connected()
        )
        context.fastmcp_context.set_state(PROXY_TOKEN_KEY, self.proxy_client.wss.token)
        context.fastmcp_context.set_state(PROXY_PORT_KEY, self.proxy_client.wss.port)

        result = await call_next(context)

        connected = self.proxy_client.is_connected()
        connection_state_changed = connected != self.last_message_connected
        self.last_message_connected = connected
        if connection_state_changed:
            await context.fastmcp_context.send_tool_list_changed()

        return result

    async def on_call_tool(self, context, call_next):
        result = await call_next(context)
        if context.message.name != INJECTED_TOOL_NAME:
            return result
        if self.proxy_client.is_connected():
            return result
        # if the tool call was for open_colab_browser_connection and there is no existing connection, try to await full connection
        await context.fastmcp_context.report_progress(
            progress=1, total=3, message="The user is not connected to the Colab UI"
        )
        await context.fastmcp_context.report_progress(
            progress=2,
            total=3,
            message="Waiting for user to connect in Colab - will wait for 60s",
        )
        await self.proxy_client.await_proxy_connection()
        if self.proxy_client.is_connected():
            await context.fastmcp_context.report_progress(
                progress=3, total=3, message="The Colab UI is successfully connected!"
            )
            return ToolResult(
                content=[TextContent(type="text", text="true")],
                structured_content={"result": True},
            )
        else:
            await context.fastmcp_context.report_progress(
                progress=3,
                total=3,
                message="Timeout while waiting for the user to connect.",
            )
            return ToolResult(
                content=[TextContent(type="text", text="false")],
                structured_content={"result": False},
            )


async def check_session_proxy_tool_fn(ctx: Context = CurrentContext()) -> bool:
    fe_connected = ctx.get_state(FE_CONNECTED_KEY)
    del ctx
    return bool(fe_connected)


check_session_proxy_tool = Tool.from_function(
    fn=check_session_proxy_tool_fn,
    name=INJECTED_TOOL_NAME,
    description="Checks whether a Google Colab proxy session is already connected. Returns a boolean representing whether the headless proxy connection is available.",
)


class ColabSessionProxy:
    def __init__(self):
        self._exit_stack = AsyncExitStack()
        self.proxy_server: FastMCPProxy | None = None
        self.proxy_client: ColabProxyClient | None = None
        # list order matters, see: https://gofastmcp.com/servers/middleware#multiple-middleware
        self.middleware: list[Middleware] = []
        self.wss: ColabWebSocketServer | None = None

    async def start_proxy_server(self):
        self.wss = await self._exit_stack.enter_async_context(ColabWebSocketServer())
        self.proxy_client = await self._exit_stack.enter_async_context(
            ColabProxyClient(self.wss)
        )
        self.proxy_server = FastMCPProxy(
            client_factory=self.proxy_client.client_factory,
            instructions="Connects to a user's Google Colab session in a browser and allows for interactions with their Google Colab notebook",
        )
        # ColabProxyMiddleware must be first because it sets the fe_connected state
        self.middleware.append(ColabProxyMiddleware(self.proxy_client))
        self.middleware.append(
            ToolInjectionMiddleware(tools=[check_session_proxy_tool])
        )

    def is_connected(self) -> bool:
        return self.proxy_client is not None and self.proxy_client.is_connected()

    def get_connected_client(self):
        if not self.is_connected():
            return None
        return self.proxy_client.proxy_mcp_client

    def build_connect_url(self, notebook_url: str | None = None) -> str | None:
        if self.wss is None:
            return None
        base_url = notebook_url or f"{COLAB}{SCRATCH_PATH}"
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or f"https://{parsed.netloc.lower()}" not in (
            COLAB,
            COLAB_ALT_DOMAIN,
        ):
            raise ValueError("Use an HTTPS Google Colab notebook URL.")
        fragment_values = dict(parse_qsl(parsed.fragment, keep_blank_values=True))
        fragment_values["mcpProxyToken"] = self.wss.token
        fragment_values["mcpProxyPort"] = str(self.wss.port)
        return urlunparse(parsed._replace(fragment=urlencode(fragment_values)))

    async def cleanup(self):
        await self._exit_stack.aclose()
