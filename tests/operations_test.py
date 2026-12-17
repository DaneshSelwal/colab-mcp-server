import unittest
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
