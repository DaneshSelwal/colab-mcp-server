"""Print a ready-to-paste MCP configuration for this checkout.

Usage: python3 scripts/mcp_config.py [json|claude-code|codex|vscode]

The output uses the absolute path of this repository and of uv, so desktop
apps that start without your shell's PATH can still launch the server.
"""

import json
import shutil
import sys
from pathlib import Path

CLIENTS = ("json", "claude-code", "codex", "vscode")


def build(client: str) -> str:
    root = Path(__file__).resolve().parents[1].as_posix()
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv was not found on PATH. Install it, then run this again.")
    uv = Path(uv).as_posix()
    args = ["--directory", root, "run", "--frozen", "--no-dev", "colab-mcp"]

    if client == "json":
        return json.dumps(
            {"mcpServers": {"colab": {"command": uv, "args": args}}}, indent=2
        )
    if client == "vscode":
        return json.dumps(
            {"servers": {"colab": {"type": "stdio", "command": uv, "args": args}}},
            indent=2,
        )
    if client == "codex":
        return "\n".join(
            [
                "[mcp_servers.colab]",
                f"command = {json.dumps(uv)}",
                f"args = {json.dumps(args)}",
                "startup_timeout_sec = 180",
                "tool_timeout_sec = 300",
            ]
        )
    quoted = " ".join(_shell_quote(part) for part in [uv, *args])
    return f"claude mcp add --scope user colab -- {quoted}"


def _shell_quote(value: str) -> str:
    if value and all(ch.isalnum() or ch in "-_./:=@" for ch in value):
        return value
    return "'" + value.replace("'", "'\\''") + "'"


def main(argv: list[str]) -> None:
    client = argv[0] if argv else "json"
    if client not in CLIENTS or len(argv) > 1:
        raise SystemExit(f"Usage: python3 scripts/mcp_config.py [{'|'.join(CLIENTS)}]")
    print(build(client))


if __name__ == "__main__":
    main(sys.argv[1:])
