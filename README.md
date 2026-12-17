# Colab MCP Server

A local Model Context Protocol server for running a coding agent against Google Colab. It exposes 26 controller tools for notebooks, runtime management, data transfer and training jobs.

**Developer preview.** The live Google sign-in flow, browser compatibility and accelerator assignment are pending verification. Review the [release checklist](RELEASE_CHECKLIST.md) before using paid resources or sensitive data. This is an independent project, unaffiliated with Google.

## Quick start

Install Python 3.13+ and [uv](https://docs.astral.sh/uv/). Run the server on the machine with your browser. The first install requires internet access.

```sh
git clone https://github.com/DaneshSelwal/colab-mcp-server.git
cd colab-mcp-server
uv sync --frozen
uv run --frozen python scripts/live_proxy_check.py
```

The live check opens a scratch notebook and appends one cell. Sign in through Google if prompted. It verifies stdout, closes the test proxy and leaves the tab open. Start a new connection for your coding agent.

### Codex

On macOS or Linux with Codex CLI installed, launch `./scripts/codex-colab` from the repository. It overrides the server path and timeouts for this process only. For other MCP hosts use stdio with the following configuration, replacing the example directory with the absolute project path.

```json
{
  "mcpServers": {
    "colab": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/colab-mcp-server", "run", "--frozen", "--no-dev", "colab-mcp"]
    }
  }
}
```

Allow at least 180 seconds for first startup and 300 seconds for tool calls. Try this prompt.

> Use attach_colab to open a scratch notebook. If connected, run print(6 * 7) using run_colab_code and report stdout. Stop on a connection error.

Keep the tab open. When browser launch fails, call `connect_colab`, open its private connection URL locally and call it again to discover capabilities. Never paste this URL in an issue or public log.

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

- **Sessions.** The first tab is named `main`. Use `open_notebook` for another named tab, `switch_notebook` to select it, and `colab_status` to inspect the selection. Serialize tab changes and edits. Names last for this server process. If a connection is lost, reconnect or open a fresh named tab and verify notebook contents.
- **Cells.** Inspect IDs before editing. Replace requires a cell ID. Use `run_all_cells` for a snapshot of code cells. A local timeout stops waiting and does not guarantee cancellation. Inspect output before retrying. Save, output retrieval, moving, deletion, Markdown and interrupt depend on frontend capabilities. `export_notebook` returns nbformat 4 source without outputs or original metadata.
- **Files.** `colab_files` supports list, mkdir, read and write below /content. Supply base64 data for writes, up to 65,536 decoded bytes. Continue with next_offset. An offset of zero creates a new file unless overwrite is true. Verify the result before appending. This API does not open files on the host. Browser calls can expose file chunks in notebook history.
- **Jobs.** `training_job(action="start", code="print(42)")` runs a standalone Python subprocess. Use the returned job_id with status or cancel on the same target. Logs and scripts live under /content/.colab-mcp-jobs. Polling a notebook creates cells. Jobs do not share notebook variables, survive VM deletion or automatically checkpoint. Write checkpoints from the training code to durable storage.
- **Trust.** Read [SECURITY.md](SECURITY.md) before using Drive or untrusted notebooks. Review the full [tool reference](docs/index.html) in the documentation site.

## Verification and GitHub Pages

```sh
uv sync --locked
uv run --frozen pytest tests -q
uv run --frozen python scripts/smoke_test.py
python3 scripts/check_site.py
uv build --wheel
```

CI checks the server on Python 3.13 and 3.14, including a local stdio handshake. A separate job checks the static website and responsive layout. CI does not use a Google account.

To publish the documentation, push the reviewed files, then configure GitHub Pages to deploy from the main branch and the /docs folder. Keep the server local. The site has no login form, analytics or server endpoints. See [GitHub Pages publishing sources](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

## License

[Apache License 2.0](LICENSE). Based on open-source work by the Google Colab team. Original copyright notices are retained.
