import json
import runpy
from pathlib import Path
from unittest import mock

import pytest
import tomllib

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mcp_config.py"
config = runpy.run_path(str(SCRIPT))


@pytest.fixture(autouse=True)
def fake_uv():
    with mock.patch("shutil.which", return_value="/opt/uv bin/uv"):
        yield


def _args():
    root = SCRIPT.parents[1].as_posix()
    return ["--directory", root, "run", "--frozen", "--no-dev", "colab-mcp"]


def test_json_and_vscode():
    entry = json.loads(config["build"]("json"))["mcpServers"]["colab"]
    assert entry == {"command": "/opt/uv bin/uv", "args": _args()}
    entry = json.loads(config["build"]("vscode"))["servers"]["colab"]
    assert entry["type"] == "stdio" and entry["args"] == _args()


def test_codex_is_valid_toml():
    entry = tomllib.loads(config["build"]("codex"))["mcp_servers"]["colab"]
    assert entry["command"] == "/opt/uv bin/uv" and entry["args"] == _args()
    assert entry["tool_timeout_sec"] == 300


def test_claude_code_quotes_paths():
    command = config["build"]("claude-code")
    assert command.startswith("claude mcp add --scope user colab -- '/opt/uv bin/uv'")
    assert command.endswith("run --frozen --no-dev colab-mcp")


def test_missing_uv_and_bad_client():
    with mock.patch("shutil.which", return_value=None), pytest.raises(SystemExit):
        config["build"]("json")
    with pytest.raises(SystemExit):
        config["main"](["unknown"])
