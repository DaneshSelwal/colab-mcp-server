<p align="center">
  <a href="https://daneshselwal.github.io/colab-mcp-server/"><img src="https://daneshselwal.github.io/colab-mcp-server/logo.svg" width="96" height="96" alt="Colab MCP logo"></a>
</p>
<h1 align="center">Colab MCP Server</h1>
<p align="center"><strong>Run Python in Google Colab from your coding agent.</strong></p>
<p align="center">
  <a href="https://daneshselwal.github.io/colab-mcp-server/guide.html">User guide</a> ·
  <a href="https://github.com/DaneshSelwal/colab-mcp-server#quick-start">Quick start</a> ·
  <a href="https://daneshselwal.github.io/colab-mcp-server/#tools">26 tools</a> ·
  <a href="https://github.com/DaneshSelwal/colab-mcp-server#troubleshooting">Troubleshooting</a>
</p>
<p align="center">
  <a href="https://github.com/DaneshSelwal/colab-mcp-server/actions/workflows/checks.yml"><img src="https://github.com/DaneshSelwal/colab-mcp-server/actions/workflows/checks.yml/badge.svg?branch=main" alt="Checks"></a>
  <img src="https://img.shields.io/badge/Python-3.13%2B-306998" alt="Python 3.13 or later">
  <a href="https://github.com/DaneshSelwal/colab-mcp-server/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-285642" alt="Apache 2.0"></a>
</p>

```sh
uvx git+https://github.com/DaneshSelwal/colab-mcp-server
```

That one line downloads and starts the server. Your agent runs it for you: see the [quick start](https://github.com/DaneshSelwal/colab-mcp-server#quick-start).

> This is an independent, extended version based on [googlecolab/colab-mcp](https://github.com/googlecolab/colab-mcp). It is not affiliated with Google. The original files keep their Google copyright notices and have been modified here.

Colab MCP Server connects an agent such as Codex to an open notebook through the Model Context Protocol (MCP). The server runs on your computer. Python runs in Colab, and you can watch the cells and outputs in your browser.

> **Status** · Notebook mode was verified against live Colab in December 2026: sign-in, cell editing and execution, files, jobs, runtime info, export and reconnect after a closed tab. Direct OAuth VM mode is experimental and not yet verified. Start with a scratch notebook.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Git](https://git-scm.com/downloads) and a browser with access to Colab. uv gets Python 3.13 and the dependencies for you. Run the agent and server on the same computer as your browser. The notebook workflow uses your browser sign-in.

### 1. Download and check

```sh
uvx git+https://github.com/DaneshSelwal/colab-mcp-server --help
```

This prints the options and exits. The first run downloads the dependencies, so later starts are quick. Without `--help` the server starts and waits silently for an MCP client.

### 2. Connect your agent

**Claude Code**

```sh
claude mcp add --scope user colab -- uvx git+https://github.com/DaneshSelwal/colab-mcp-server
```

**Codex**

```sh
codex mcp add colab -- uvx git+https://github.com/DaneshSelwal/colab-mcp-server
```

Long cells need a longer limit. Add these two lines under `[mcp_servers.colab]` in `~/.codex/config.toml`:

```toml
startup_timeout_sec = 180
tool_timeout_sec = 300
```

**VS Code**, in `.vscode/mcp.json`:

```json
{
  "servers": {
    "colab": {
      "type": "stdio",
      "command": "uvx",
      "args": ["git+https://github.com/DaneshSelwal/colab-mcp-server"]
    }
  }
}
```

**Claude Desktop, Cursor, Windsurf and most other clients** (JSON config):

```json
{
  "mcpServers": {
    "colab": {
      "command": "uvx",
      "args": ["git+https://github.com/DaneshSelwal/colab-mcp-server"]
    }
  }
}
```

Restart the client and look for `colab_status` in its tool list. If the client asks for a transport, choose **stdio**. If a desktop app cannot find `uvx`, use its full path, which `which uvx` (macOS, Linux) or `where uvx` (Windows) prints. The [user guide](https://daneshselwal.github.io/colab-mcp-server/guide.html#connect) shows where each client keeps its settings.

<details>
<summary>Install from PyPI</summary>

The PyPI name is `colab-mcp-server`. Once [its PyPI page](https://pypi.org/project/colab-mcp-server/) exists, `uvx colab-mcp-server` and `pip install colab-mcp-server` will work too. Until then, use the GitHub line above. The similarly named `colab-mcp` on PyPI is someone else's package, not this project.

</details>

### 3. Run your first cell

Paste this prompt into your agent.

> Call `attach_colab` with no URL to open a scratch notebook. When connected, use `run_colab_code` to run `print(6 * 7)`. Report stdout and the cell ID. Stop if the notebook cannot connect.

Sign in on Google's page and approve the connection if prompted. Keep the tab open. Look for **42** in the notebook and in the agent’s reply. Never send your password, OAuth token or connection URL to anyone.

## Try these prompts

| Goal | Prompt |
|---|---|
| Inspect a notebook | “List the cells and summarize what they do. Don’t run or edit anything.” |
| Check GPU access | “Use get_runtime_info on the notebook and report the GPU name and free disk space. Leave the hardware unchanged.” |
| Follow an experiment | “List training jobs and show the latest log lines for the running job.” |
| Kaggle data on a GPU | “Download the Kaggle dataset owner/name with kagglehub, train a classifier and copy metrics.json back to ./results.” |
| Save a model | “Save the trained model to /content/drive/MyDrive/colab-mcp/run-001, then upload /content/model to Kaggle with kagglehub.model_upload.” |
| Export code | “Export the active notebook as a source-only .ipynb and save it locally as experiment.ipynb.” |

See the [searchable tool reference](https://daneshselwal.github.io/colab-mcp-server/#tools) for all 26 commands.

## Troubleshooting

| Symptom | What to check |
|---|---|
| The agent cannot find the server | Run `uvx git+https://github.com/DaneshSelwal/colab-mcp-server --help` in a terminal, then restart the client. Desktop apps may need the full path of `uvx`. |
| The first start times out | The first run downloads the dependencies. Run the `--help` line from step 1 once, then restart the client. |
| The tab opened in the wrong Chrome profile | Click into a window of the right profile and call `attach_colab` again, or paste the URL from `connect_colab` into a tab of that profile. |
| The tab did not open | Use `connect_colab` to obtain the private connection URL. Open it locally, sign in, then call `connect_colab` again. |
| A call timed out | Check the existing cell and output before retrying. The kernel may still be running. |
| A call failed with "Connection closed" | The tab closed or reloaded during the call. Call `attach_colab` to reconnect, then check the cell before retrying. |
| A notebook operation is unavailable | Inspect `colab_status` for the active tab’s capabilities. Some actions require the Colab interface. |

## Execution targets

| | Notebook | Direct |
|---|---|---|
| Identity | Current named browser tab | Separate OAuth VM |
| Authentication | Signed-in Colab browser session | Desktop OAuth client and Google consent |
| Hardware | Requires a compatible frontend tool or manual selection | Requests CPU, GPU or TPU through the assignment client |
| Execution | Visible cells | Jupyter kernel |
| Shutdown | Ends the local connection | Attempts to release the managed VM |

The default process enables the notebook proxy. Notebook calls fail when unattached. Explicit direct tools can initialize OAuth on demand. Use `--disable-proxy --enable-runtime` for direct-only operation, where notebook code and ML helpers use the direct runtime. The optional `--enable-runtime` flag authorizes at startup and adds prefixed runtime tools.

### Direct runtime setup

Supply a desktop OAuth client configuration authorized for the requested Colab scopes. Use `--client-oauth-config /path/outside/repo/client.json` or the default `colab-mcp-oauth-config.json` in the working directory. Approval for the Colab scope depends on Google and your account. The local callback uses port 53919. The token cache defaults to `~/.colab-mcp-auth-token.json`. Use `--auth-token-path` to separate account profiles. Authenticate only through Google.

Example MCP calls, in order, for a disposable direct VM:

```text
change_runtime(target="direct", hardware="GPU", accelerator="T4")
get_runtime_info(target="direct")
run_runtime_code(code="print('hello')")
runtime_action(target="direct", action="disconnect", confirm_reset=true)
```

Hardware requests are subject to [Google's limits](https://research.google.com/colaboratory/faq.html). Accepted GPU requests include T4, L4 and A100. TPU requests include V2-8, V5E-1 and V6E-1. These are request names, not a live inventory. Provisioning can fail even after a previous VM is released. Replacing a direct VM requires `confirm_reset=true` and discards local files and kernel state. Verify the returned assignment and probe the hardware. Check your Colab sessions after a crash.

For an attached notebook use `change_runtime(target="notebook", hardware="CPU", confirm_reset=true)`. If unsupported, use **Runtime → Change runtime type** in that tab. The server never substitutes a direct VM for this request.

## Workflow guide

- **Sessions.** The first tab is named `main`. Use `open_notebook` for another named tab, `switch_notebook` to select it, and `colab_status` to inspect the selection. Serialize tab changes and edits. Names last for this server process. If a tab closes or reloads, pending calls fail with "Connection closed". Call `attach_colab` to reconnect the same tab name, then verify notebook contents.
- **Cells.** Inspect IDs before editing. Replace requires a cell ID. Use `run_all_cells` for a snapshot of code cells. A local timeout stops waiting and does not guarantee cancellation. Inspect output before retrying. Save, output retrieval, moving, deletion, Markdown and interrupt depend on frontend capabilities. `export_notebook` returns nbformat 4 source without outputs or original metadata.
- **Files.** `colab_files` supports list, mkdir, read and write below /content. Supply base64 data for writes, up to 65,536 decoded bytes. Continue with next_offset. An offset of zero creates a new file unless overwrite is true. Verify the result before appending. This API does not open files on the host. Browser calls can expose file chunks in notebook history.
- **Jobs.** `training_job(action="start", code="print(42)")` runs a standalone Python subprocess. Use the returned job_id with status or cancel on the same target. Logs and scripts live under /content/.colab-mcp-jobs. Notebook helper calls (files, jobs, runtime probes, Drive mount) run in a temporary cell that is deleted after success when the frontend supports deletion. Failed helper cells stay for inspection. Jobs do not share notebook variables, survive VM deletion or automatically checkpoint. Write checkpoints from the training code to Google Drive, or upload finished models with `kagglehub.model_upload` or `kagglehub.dataset_upload`. See [Save models and results](https://daneshselwal.github.io/colab-mcp-server/guide.html#save).
- **Guide.** The [user guide](https://daneshselwal.github.io/colab-mcp-server/guide.html) walks through setup, client configuration, workflows and troubleshooting.
- **Current Colab support.** The live frontend exposes cell listing, append, replace, run, Markdown, move and delete. It does not expose save, separate output reads, interrupt, restart or hardware changes; use the Colab menus for those.
- **Trust.** Read [SECURITY.md](https://github.com/DaneshSelwal/colab-mcp-server/blob/main/SECURITY.md) before using Drive or untrusted notebooks. Review the full [tool reference](https://daneshselwal.github.io/colab-mcp-server/#tools) in the documentation site.

## Development

Clone the repository if you want to change the code or run the exact locked dependency versions.

```sh
git clone https://github.com/DaneshSelwal/colab-mcp-server.git
cd colab-mcp-server
uv sync --frozen
python3 scripts/mcp_config.py claude-code   # or codex, json, vscode
```

The last command prints a configuration for this clone with full paths filled in. Use `python` instead of `python3` on Windows. For a one-off Codex session on macOS or Linux, run `./scripts/codex-colab`. Clones that already use the `colab-mcp` command keep working, because both command names start the same server.

`uv run --frozen --no-dev python scripts/live_proxy_check.py` tests the connection without an agent. It opens its own scratch notebook, runs one cell and checks the output.

Run the checks:

```sh
uv sync --locked
uv run --frozen pytest tests -q
uv run --frozen python scripts/smoke_test.py
python3 scripts/check_site.py
uv build --wheel
```

CI checks the server on Python 3.13 and 3.14 with the locked, the newest and the oldest allowed dependencies. It also runs the one line install from GitHub on Linux, macOS and Windows, does the MCP handshake and lists the 26 tools. A separate job checks the static website and responsive layout. CI does not use a Google account.

The [documentation site](https://daneshselwal.github.io/colab-mcp-server/) is served from `main/docs`. Keep credentials and connection artifacts out of that directory. See the [release checklist](https://github.com/DaneshSelwal/colab-mcp-server/blob/main/RELEASE_CHECKLIST.md) before publishing a release.

## License

[Apache License 2.0](https://github.com/DaneshSelwal/colab-mcp-server/blob/main/LICENSE). Based on [googlecolab/colab-mcp](https://github.com/googlecolab/colab-mcp), open-source work by the Google Colab team. Original copyright notices are retained.
