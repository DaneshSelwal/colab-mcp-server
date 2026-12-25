"""Start an installed server, do the MCP handshake and list its tools.

Usage: python3 scripts/check_install.py [--version X.Y.Z] COMMAND [ARGUMENTS...]
Example: python3 scripts/check_install.py uvx git+https://github.com/DaneshSelwal/colab-mcp-server

Uses only the standard library and needs no Google account. The expected tool
names come from the tool reference in docs/index.html.
"""

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

TIMEOUT = 300  # seconds; the first start downloads the dependencies


def check(command, version=None):
    page = Path(__file__).resolve().parents[1] / "docs" / "index.html"
    expected = set(re.findall(r"<dt>([a-z_]+)</dt>", page.read_text(encoding="utf-8")))
    started = time.monotonic()
    server = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"
    )
    timer = threading.Timer(TIMEOUT, server.kill)
    timer.start()

    def send(method, params, request_id=None):
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            message["id"] = request_id
        server.stdin.write(json.dumps(message) + "\n")
        server.stdin.flush()
        while request_id is not None:
            line = server.stdout.readline()
            if not line:
                raise SystemExit(f"The server stopped or timed out during {method}")
            reply = json.loads(line)  # stdout must carry nothing but MCP messages
            if reply.get("id") == request_id:
                if "error" in reply:
                    raise SystemExit(f"{method} failed: {reply['error']}")
                return reply["result"]

    try:
        hello = send(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "install-check", "version": "1"},
            },
            1,
        )
        seconds = time.monotonic() - started
        send("notifications/initialized", {})
        tools = [tool["name"] for tool in send("tools/list", {}, 2)["tools"]]
        status = send("tools/call", {"name": "colab_status", "arguments": {}}, 3)
        server.stdin.close()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            raise SystemExit("The server did not exit after its input closed")
    finally:
        timer.cancel()
        if server.poll() is None:
            server.kill()

    info = hello["serverInfo"]
    if len(tools) != len(expected) or set(tools) != expected:
        raise SystemExit(f"Tools differ: {sorted(set(tools) ^ expected)}")
    if status.get("isError"):
        raise SystemExit(f"colab_status failed: {status}")
    if version and info["version"] != version:
        raise SystemExit(f"Expected version {version}, got {info['version']}")
    print(f"Command:   {' '.join(command)}")
    print(f"Handshake: {info['name']} {info['version']} in {seconds:.1f} s")
    print(f"Tools:     {len(tools)}\n  " + "\n  ".join(sorted(tools)))


if __name__ == "__main__":
    arguments = sys.argv[1:]
    wanted = None
    if arguments[:1] == ["--version"]:
        wanted, arguments = arguments[1], arguments[2:]
    if not arguments:
        raise SystemExit(__doc__)
    check(arguments, wanted)
