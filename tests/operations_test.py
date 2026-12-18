import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from colab_mcp import client
from colab_mcp.notebook_control import NotebookController, ProxyNotebookBackend
from colab_mcp.runtime import ColabRuntimeTool


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tool = ColabRuntimeTool()
        self.api = Mock()
        self.tool._ColabRuntimeTool__colab_prod_client = self.api
        self.tool.start = Mock()
        self.api.assign.return_value = SimpleNamespace(
            variant=client.AssignmentVariant.GPU,
            accelerator=client.Accelerator.T4,
            machine_shape=client.Shape.STANDARD,
            endpoint="vm",
        )

    def test_gpu_and_cpu_change(self):
        result = self.tool.provision("GPU", "T4")
        self.assertEqual(result["accelerator"], "T4")
        self.assertEqual(
            self.api.assign.call_args.args[1:],
            (client.Variant.GPU, client.Accelerator.T4),
        )
        self.tool.provision("GPU", "T4")
        self.api.assign.assert_called_once()
        with self.assertRaises(ValueError):
            self.tool.provision("CPU")
        with self.assertRaises(ValueError):
            self.tool.provision("CPU", "A100", True)
        self.api.unassign.assert_not_called()
        self.api.assign.return_value = SimpleNamespace(
            variant=client.AssignmentVariant.DEFAULT,
            accelerator=client.Accelerator.NONE,
            machine_shape=client.Shape.STANDARD,
            endpoint="new-vm",
        )
        self.assertEqual(
            self.tool.provision("CPU", confirm_reset=True)["hardware"], "CPU"
        )
        self.api.unassign.assert_called_once_with("vm")

    def test_wrong_allocation_released(self):
        with self.assertRaises(RuntimeError):
            self.tool.provision("GPU", "A100")
        self.api.unassign.assert_called_once_with("vm")
        self.assertFalse(self.tool.describe()["assigned"])

    def test_failed_start_releases_vm(self):
        self.tool.start.side_effect = RuntimeError("no kernel")
        with self.assertRaises(RuntimeError):
            self.tool.provision("GPU")
        self.api.unassign.assert_called_once_with("vm")


class NotebookTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.proxy = Mock()
        self.client = self.proxy.get_connected_client.return_value
        self.client.list_tools = AsyncMock(
            return_value=[
                {"name": "get_cells"},
                {"name": "run_code_cell"},
                {
                    "name": "add_code_cell",
                    "inputSchema": {"properties": {"cellIndex": {}, "code": {}}},
                },
                {"name": "delete_cell", "description": "run a cell after deleting it"},
            ]
        )
        self.backend = ProxyNotebookBackend(self.proxy)
        await self.backend.connect()
        self.controller = NotebookController(session_proxy=self.proxy)
        self.controller.visible_backend = self.backend

    async def test_schema_and_inline_results(self):
        self.client.call_tool = AsyncMock(
            side_effect=[[], {"cellId": "real"}, {"stdout": "42"}]
        )
        cell = await self.backend.write_cell("print(42)", None, "append")
        result = await self.backend.run_cell(cell.cell_id, True, 5)
        self.assertEqual(result.stdout, "42")
        self.assertEqual(
            self.client.call_tool.await_args_list[1].kwargs["arguments"],
            {"cellIndex": 0, "code": "print(42)"},
        )

    async def test_unsupported_change_never_starts_direct_vm(self):
        result = await self.controller.operations.change_runtime("notebook", "GPU")
        self.assertFalse(result["changed"])
        self.assertIsNone(self.controller.runtime_tool)

    async def test_unknown_id_cannot_delete_last_cell(self):
        self.client.call_tool = AsyncMock(return_value=[{"cellId": "safe"}])
        with self.assertRaises(ValueError):
            await self.controller.operations.edit_notebook(
                "delete", "unknown", confirm=True
            )
        self.client.call_tool.assert_awaited_once_with("get_cells", arguments={})

    async def test_do_not_retry_after_typeerror(self):
        self.client.call_tool = AsyncMock(side_effect=TypeError("decode failed"))
        with self.assertRaises(TypeError):
            await self.backend._invoke_tool("delete", cellId="abc")
        self.client.call_tool.assert_awaited_once()


class HelperCellTests(unittest.IsolatedAsyncioTestCase):
    def _controller(self, stdout, status="ok", tools=("delete",)):
        from colab_mcp.models import CellDetail, CellSummary, ColabExecutionResult

        backend = Mock()
        backend.tool_map = {name: name for name in tools}
        backend.write_cell = AsyncMock(return_value=CellDetail(cell_id="helper"))
        backend.run_cell = AsyncMock(
            return_value=ColabExecutionResult(
                status=status, stdout=stdout, error_name=None if status == "ok" else "X"
            )
        )
        backend.list_cells = AsyncMock(
            return_value=[CellSummary(cell_id="user"), CellSummary(cell_id="helper")]
        )
        backend._invoke_tool = AsyncMock()
        controller = NotebookController()
        controller.visible_backend = backend
        return controller, backend

    async def test_successful_call_removes_its_cell(self):
        from colab_mcp import remote

        controller, backend = self._controller("")
        _, marker = remote.build_command(remote.resources)
        with unittest.mock.patch.object(
            remote, "build_command", return_value=("code", marker)
        ):
            backend.run_cell.return_value.stdout = marker + '{"ok": true}\n'
            result = await controller.operations.get_runtime_info()
        self.assertEqual(result, {"ok": True})
        backend._invoke_tool.assert_awaited_once_with(
            "delete", cellId="helper", cellIndex=1
        )

    async def test_failed_call_keeps_its_cell(self):
        controller, backend = self._controller("", status="error")
        with self.assertRaises(RuntimeError):
            await controller.operations.get_runtime_info()
        backend._invoke_tool.assert_not_awaited()

    async def test_without_delete_capability_cell_stays(self):
        from colab_mcp import remote

        controller, backend = self._controller("", tools=())
        _, marker = remote.build_command(remote.resources)
        with unittest.mock.patch.object(
            remote, "build_command", return_value=("code", marker)
        ):
            backend.run_cell.return_value.stdout = marker + "{}\n"
            await controller.operations.get_runtime_info()
        backend._invoke_tool.assert_not_awaited()


class OutputRoundTripTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_cell_id_skips_cell_listing(self):
        backend = ProxyNotebookBackend(Mock())
        backend.tool_map = {"get_output": "get_code_cell_output", "list_cells": "x"}
        backend.list_cells = AsyncMock()
        backend._invoke_tool_name = AsyncMock(return_value={"outputs": []})
        await backend.get_output("abc123")
        backend.list_cells.assert_not_awaited()
