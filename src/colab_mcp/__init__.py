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

import argparse
import asyncio
import datetime
import logging
import os
import sys
import tempfile
from importlib import metadata

from fastmcp import FastMCP
from fastmcp.utilities import logging as fastmcp_logger

from colab_mcp import auth, runtime
from colab_mcp.notebook_control import NotebookController
from colab_mcp.session import ColabSessionProxy

try:
    __version__ = metadata.version("colab-mcp-server")
except metadata.PackageNotFoundError:  # running from a source tree
    __version__ = "0+unknown"

mcp = FastMCP(name="ColabMCP", version=__version__)


def init_logger(logdir):
    os.makedirs(logdir, exist_ok=True)
    log_filename = datetime.datetime.now().strftime(
        f"{logdir}/colab-mcp.%Y-%m-%d_%H-%M-%S.log"
    )
    logging.basicConfig(
        format="%(asctime)s %(levelname)s:%(message)s",
        datefmt="%m/%d/%Y %I:%M:%S %p",
        filename=log_filename,
        level=logging.INFO,  # Set the minimum logging level to capture
    )
    fastmcp_logger.get_logger("colab-mcp").info("logging to %s" % log_filename)


def parse_args(v):
    parser = argparse.ArgumentParser(
        description="ColabMCP is an MCP server that lets you interact with Colab."
    )
    parser.add_argument(
        "--version", action="version", version=f"colab-mcp-server {__version__}"
    )
    parser.add_argument(
        "-l",
        "--log",
        help="if set, use this directory as a location for logfiles (if unset, will log to %s/colab-mcp-logs/)"
        % tempfile.gettempdir(),
        action="store",
        default=tempfile.mkdtemp(prefix="colab-mcp-logs-"),
    )
    parser.add_argument(
        "-r",
        "--enable-runtime",
        help="if set, export tools to talk directly to the Colab Jupyter runtime (disabled by default).",
        action="store_true",
        default=False,
    )
    proxy_group = parser.add_mutually_exclusive_group()
    proxy_group.add_argument(
        "--enable-proxy",
        dest="enable_proxy",
        help="if set, enable the runtime proxy (enabled by default).",
        action="store_true",
    )
    proxy_group.add_argument(
        "--disable-proxy",
        dest="enable_proxy",
        help="if set, disable the runtime proxy.",
        action="store_false",
    )
    parser.set_defaults(enable_proxy=True)
    parser.add_argument(
        "-c",
        "--client-oauth-config",
        help="client oauth config json",
        action="store",
        default="colab-mcp-oauth-config.json",
    )
    parser.add_argument(
        "--auth-token-path",
        help="path to the cached Colab OAuth token file",
        action="store",
        default=auth.TOKEN_CONFIG_PATH,
    )
    return parser.parse_args(v)


async def main_async():
    args = parse_args(sys.argv[1:])
    init_logger(args.log)
    crt = None
    session_mcp = None

    if args.enable_runtime:
        # preemptively initialize credentials when we start so they're available
        try:
            auth.get_credentials(
                args.client_oauth_config, token_path=args.auth_token_path
            )
        except PermissionError as e:
            sys.exit(f"failed to initialize authentication credentials, exiting - {e}")

        crt = runtime.ColabRuntimeTool(
            client_oauth_config=args.client_oauth_config,
            token_path=args.auth_token_path,
        )
        logging.info("enabling runtime tools")
        mcp.mount(crt.mcp, prefix="runtime")

    if args.enable_proxy:
        logging.info("enabling session proxy tools")
        session_mcp = ColabSessionProxy()
        await session_mcp.start_proxy_server()
        # Expose the controller only. Raw tools would stay bound to the first tab.

    notebook_controller = NotebookController(
        session_proxy=session_mcp,
        runtime_tool=crt,
        runtime_tool_factory=lambda: runtime.ColabRuntimeTool(
            client_oauth_config=args.client_oauth_config,
            token_path=args.auth_token_path,
        ),
    )
    logging.info("enabling notebook control tools")
    mcp.mount(notebook_controller.mcp)

    try:
        await mcp.run_async()

    finally:
        try:
            await notebook_controller.operations.close()
        finally:
            try:
                if session_mcp:
                    await session_mcp.cleanup()
            finally:
                tool = crt or notebook_controller.runtime_tool
                if tool is not None:
                    await asyncio.to_thread(tool.stop)


def main() -> None:
    asyncio.run(main_async())
