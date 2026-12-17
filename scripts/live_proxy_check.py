"""Run with uv run python scripts/live_proxy_check.py on the browser's machine."""

import asyncio
import secrets

from colab_mcp.notebook_control import NotebookController
from colab_mcp.session import ColabSessionProxy


async def check():
    proxy = ColabSessionProxy()
    try:
        await proxy.start_proxy_server()
        controller = NotebookController(session_proxy=proxy)
        print(
            "Opening a scratch notebook. Sign in to Google in the browser if prompted."
        )
        status = await controller.attach_colab(timeout_seconds=180)
        if not status["connected"]:
            raise SystemExit(status["message"])

        marker = secrets.token_hex(8)
        async with asyncio.timeout(150):
            cell = await controller.write_colab_cell(
                f"print('{marker}')", mode="append"
            )
            result = await controller.run_colab_cell(cell.cell_id, timeout_seconds=120)
            if result.status == "error":
                raise SystemExit(f"Cell execution failed ({result.error_name}).")
            while marker not in result.stdout:
                await asyncio.sleep(1)
                result = await controller.get_colab_output(cell.cell_id)
                if result.status == "error":
                    raise SystemExit(f"Output check failed ({result.error_name}).")
        print(
            "Verified scratch notebook connection, cell creation, execution and stdout."
        )
    finally:
        await proxy.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(check())
    except TimeoutError:
        raise SystemExit("Timed out waiting for the browser or cell output.") from None
