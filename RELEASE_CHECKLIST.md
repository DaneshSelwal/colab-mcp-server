# Release checklist

Keep the developer preview label until the following checks pass for the revision being released. Record the revision, OS, Python version and pass or fail for each live check without account details.

## Automated checks

- [ ] Install from the lockfile on clean Python 3.13 and 3.14 runners.
- [ ] Pass lint, unit tests, the local MCP stdio handshake and the smoke test.
- [ ] Build and install the wheel in a clean environment and verify both entry points, colab-mcp-server and colab-mcp.
- [ ] Pass the one line install from GitHub on Linux, macOS and Windows with the handshake and all 26 tools.
- [ ] Verify the documentation registry, search input, asset links and mobile and desktop layouts.

## Disposable notebook

- [ ] Run scripts/live_proxy_check.py. Verify sign-in, connection, cell execution and stdout.
- [ ] Confirm the listed frontend capabilities reflect the current Colab version.
- [ ] Test read, append, replace, Markdown, output, run all, export and save. Record unsupported tools.
- [ ] Switch between two named scratch tabs and verify edits reach only the selected tab.
- [ ] Verify a slow call times out without rerunning the cell. Check disconnect and reattachment.
- [ ] Round-trip synthetic file chunks. Run a small job, inspect logs, cancel and verify termination.

## Optional OAuth and compute checks

- [ ] Test with an approved OAuth client. Check first consent, private cache permissions and refresh.
- [ ] Confirm CPU assignment and release. Only request paid accelerators with the account owner's approval.
- [ ] Match requested and observed hardware. Verify mismatches, denial, restart and cleanup.
- [ ] Confirm a failed notebook change does not allocate a direct VM. Verify no VM remains after teardown.

## Public release

- [ ] Review the staged diff and history for secrets, tokens, user paths, logs and notebook output.
- [ ] Confirm original copyright and license notices. Review the support matrix and unresolved issues.
- [ ] Publish only docs through Pages. Check the deployed site and the one line install from a clean directory.

## PyPI

- [ ] Once only, on pypi.org: add a pending trusted publisher for project colab-mcp-server with owner DaneshSelwal, repository colab-mcp-server, workflow release.yml and environment pypi.
- [ ] Set the version in pyproject.toml, run `uv lock` and merge to main with green checks. Run the Release workflow by hand to rehearse the build.
- [ ] Push the matching tag, for example v0.3.0. The Release workflow tests, publishes to PyPI and then makes the GitHub release.
- [ ] Check `uvx colab-mcp-server --version` in a clean directory. After the first release, move the PyPI line to the top of the README, website and guide.
