"""Agent tools. Browser and direct runtimes always have separate identities."""

import asyncio
import logging
import re
from typing import Literal

from colab_mcp import remote

Target = Literal["notebook", "direct"]
Hardware = Literal["CPU", "GPU", "TPU"]


class Operations:
    def __init__(self, controller):
        self.controller = controller
        self.sessions = {"main": controller.session_proxy}
        self.active = "main"
        self.lock = asyncio.Lock()

    def register(self, mcp):
        for fn in (
            self.colab_status,
            self.open_notebook,
            self.switch_notebook,
            self.edit_notebook,
            self.run_all_cells,
            self.export_notebook,
            self.change_runtime,
            self.runtime_action,
            self.list_direct_sessions,
            self.get_runtime_info,
            self.colab_files,
            self.mount_google_drive,
            self.training_job,
        ):
            mcp.tool(fn)

    async def close(self):
        for key, session in self.sessions.items():
            if key != "main":
                await session.cleanup()

    async def colab_status(self) -> dict:
        """List named tabs, active notebook capabilities and direct VM state without allocating."""
        c = self.controller
        return {
            "active": self.active,
            "tabs": {k: bool(v and v.is_connected()) for k, v in self.sessions.items()},
            "capabilities": c.capabilities
            if c.session_proxy and c.session_proxy.is_connected()
            else [],
            "direct": await asyncio.to_thread(c.runtime_tool.describe)
            if c.runtime_tool
            else {"assigned": False},
        }

    def _select(self, name):
        c = self.controller
        c.session_proxy = self.sessions[name]
        c.visible_backend = c.execution_backend = c.visible_backend_name = None
        c.capabilities = []
        self.active = name

    async def open_notebook(self, name: str, notebook_url: str | None = None) -> dict:
        """Open a named tab, optionally with a Colab URL. Defaults to a scratch notebook."""
        from colab_mcp.session import ColabSessionProxy

        async with self.lock:
            if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", name) or name in self.sessions:
                raise ValueError(
                    "Use a unique tab name of 1–48 letters, digits, - or _"
                )
            if not self.sessions["main"]:
                raise ValueError("Enable the browser proxy first")
            proxy = ColabSessionProxy()
            previous = self.active
            snapshot = (
                self.controller.visible_backend,
                self.controller.execution_backend,
                self.controller.visible_backend_name,
                self.controller.capabilities,
            )
            try:
                await proxy.start_proxy_server()
                self.sessions[name] = proxy
                self._select(name)
                return await self.controller.attach_colab(notebook_url)
            except BaseException:
                self.sessions.pop(name, None)
                self._select(previous)
                (
                    self.controller.visible_backend,
                    self.controller.execution_backend,
                    self.controller.visible_backend_name,
                    self.controller.capabilities,
                ) = snapshot
                await proxy.cleanup()
                raise

    async def switch_notebook(self, name: str) -> dict:
        """Select an open tab and refresh its tools. Use attach_colab to reconnect."""
        async with self.lock:
            if name not in self.sessions:
                raise ValueError("Unknown tab. See colab_status.")
            self._select(name)
            status = await self.controller.connect_colab()
            return {"connected": status.connected, **(await self.colab_status())}

    async def edit_notebook(
        self,
        action: Literal["markdown", "move", "delete", "clear_outputs"],
        cell_id: str | None = None,
        index: int | None = None,
        text: str = "",
        confirm: bool = False,
    ) -> dict:
        """Insert markdown, move or delete a cell, or clear all outputs. Indices start at zero."""
        backend = self.controller._require_visible_backend()
        if action in ("delete", "clear_outputs") and not confirm:
            raise ValueError("Destructive action requires confirm=true")
        args = {}
        if action != "clear_outputs":
            cells = await backend.list_cells()
            if action == "markdown":
                position = len(cells) if index is None else index
                if not 0 <= position <= len(cells):
                    raise ValueError("Invalid insertion index")
                args = {"cellIndex": position, "text": text}
            else:
                if not cell_id:
                    raise ValueError("Supply a cell ID")
                source = await backend._resolve_cell_index(cell_id, cached_cells=cells)
                if not 0 <= source < len(cells):
                    raise ValueError("Invalid source index")
                args = {"cellId": cells[source].cell_id, "cellIndex": source}
                if action == "move":
                    if index is None or not 0 <= index < len(cells):
                        raise ValueError("Invalid destination index")
                    args["newIndex"] = index
        return {
            "action": action,
            "response": await backend._invoke_tool(action, **args),
        }

    async def run_all_cells(
        self, timeout_seconds: int = 120, stop_on_error: bool = True
    ) -> dict:
        """Run a snapshot of code cells in order. Timeout applies to each cell."""
        backend = self.controller._require_visible_backend()
        results = []
        for cell in await backend.list_cells():
            if cell.cell_type.lower() != "code":
                continue
            result = await backend.run_cell(cell.cell_id, True, timeout_seconds)
            results.append(
                {
                    "cell_id": cell.cell_id,
                    "status": result.status,
                    "error": result.error_name,
                }
            )
            if result.error_name == "TimeoutError" or (
                stop_on_error and result.status == "error"
            ):
                break
        return {"results": results}

    async def export_notebook(self) -> dict:
        """Return a source-only nbformat 4 snapshot. Excludes outputs and credentials metadata."""
        backend = self.controller._require_visible_backend()
        cells = []
        for summary in await backend.list_cells():
            detail = await backend.read_cell(summary.cell_id)
            code = summary.cell_type.lower() == "code"
            cell = {
                "cell_type": "code" if code else "markdown",
                "metadata": {},
                "source": detail.code,
            }
            if code:
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)
        return {"nbformat": 4, "nbformat_minor": 4, "metadata": {}, "cells": cells}

    async def change_runtime(
        self,
        target: Target,
        hardware: Hardware,
        accelerator: str | None = None,
        confirm_reset: bool = False,
    ) -> dict:
        """Request CPU, GPU (T4/L4/A100) or TPU. Direct allocates a separate OAuth VM.
        Replacing a VM discards local state and may consume compute units.
        """
        if target == "direct":
            return await asyncio.to_thread(
                self.controller._get_runtime_tool().provision,
                hardware,
                accelerator,
                confirm_reset,
            )
        backend = self.controller._require_visible_backend()
        name = backend.tool_map.get("hardware")
        fields = backend.schemas.get(name, {}).get("properties", {})
        if not {"runtimeType", "runtime_type", "hardware", "variant"}.intersection(
            fields
        ):
            return {
                "changed": False,
                "target": target,
                "message": "Use Runtime > Change runtime type in this Colab tab, then get_runtime_info.",
            }
        if not confirm_reset:
            raise ValueError(
                "Changing this notebook runtime requires confirm_reset=true"
            )
        args = {"hardware": hardware}
        if accelerator:
            if "accelerator" not in fields:
                raise ValueError("This tab does not expose accelerator selection")
            args["accelerator"] = accelerator
        return {
            "target": target,
            "response": await backend._invoke_tool("hardware", **args),
        }

    async def runtime_action(
        self,
        target: Target,
        action: Literal["restart", "disconnect", "interrupt"],
        confirm_reset: bool = False,
    ) -> dict:
        """Control a runtime. Direct restart releases the VM and provisions a fresh one."""
        if action != "interrupt" and not confirm_reset:
            raise ValueError("Save work first, then supply confirm_reset=true")
        if target == "notebook":
            backend = self.controller._require_visible_backend()
            return {"target": target, "response": await backend._invoke_tool(action)}
        tool = self.controller._get_runtime_tool()
        if action == "restart":
            return await asyncio.to_thread(tool.restart, confirm_reset)
        if action == "disconnect":
            await asyncio.to_thread(tool.stop)
        else:
            await asyncio.to_thread(tool.interrupt)
        return await asyncio.to_thread(tool.describe)

    async def list_direct_sessions(self) -> list[dict]:
        """List OAuth runtime assignments without returning tokens or proxy URLs."""
        tool = self.controller._get_runtime_tool()
        items = await asyncio.to_thread(
            lambda: tool.colab_prod_client.list_assignments()
        )
        return [
            {
                "variant": item.variant.name,
                "accelerator": item.accelerator.value,
                "shape": item.machine_shape.name,
            }
            for item in items
        ]

    async def _execute(self, target, operation, **params):
        code, marker = remote.build_command(operation, **params)
        if target == "direct":
            result = await self.controller.run_runtime_code(code)
        else:
            backend = self.controller._require_visible_backend()
            cell = await backend.write_cell(code, None, "append")
            result = await backend.run_cell(cell.cell_id, True, 180)
            decoded = remote.decode_result(result, marker)
            await self._remove_helper_cell(backend, cell.cell_id)
            return decoded
        return remote.decode_result(result, marker)

    async def _remove_helper_cell(self, backend, cell_id):
        """Delete a helper cell after a successful call so polling leaves no clutter.

        Failed or timed-out cells stay visible for inspection.
        """
        if "delete" not in getattr(backend, "tool_map", {}):
            return
        try:
            cells = await backend.list_cells()
            index = next(i for i, c in enumerate(cells) if c.cell_id == cell_id)
            await backend._invoke_tool("delete", cellId=cell_id, cellIndex=index)
        except Exception:
            logging.info("Left helper cell %s in the notebook", cell_id)

    async def get_runtime_info(self, target: Target = "notebook") -> dict:
        """Probe CPU, memory, disk and NVIDIA GPU use. Notebook probes use a temporary cell."""
        return await self._execute(target, remote.resources)

    async def mount_google_drive(self) -> dict:
        """Mount Drive in the active notebook. Google may require browser approval."""
        return await self._execute("notebook", remote.mount_drive)

    async def colab_files(
        self,
        action: Literal["list", "mkdir", "read", "write"],
        path: str = "/content",
        target: Target = "notebook",
        data: str = "",
        offset: int = 0,
        limit: int = 32768,
        overwrite: bool = False,
    ) -> dict:
        """Operate under /content. Read/write base64 chunks up to 64 KiB. Continue at next_offset.
        Notebook transfers put chunks in visible cells. Use direct for private files.
        """
        if len(data) > 87384:
            raise ValueError("Upload in chunks of at most 64 KiB")
        return await self._execute(
            target,
            remote.files,
            action=action,
            path=path,
            data=data,
            offset=offset,
            limit=limit,
            overwrite=overwrite,
        )

    async def training_job(
        self,
        action: Literal["start", "list", "status", "cancel"],
        target: Target = "notebook",
        code: str = "",
        job_id: str = "",
        tail_bytes: int = 4096,
    ) -> dict:
        """Run standalone Python in a subprocess, poll log tails or cancel by job ID.
        Jobs share the VM filesystem, not notebook variables. Save checkpoints to durable storage.
        """
        return await self._execute(
            target,
            remote.jobs,
            action=action,
            code=code,
            job_id=job_id,
            tail_bytes=tail_bytes,
        )
