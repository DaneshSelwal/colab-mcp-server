"""Exercise the actual generated Colab code locally without requiring a Google account."""

import base64
import contextlib
import importlib.util
import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "remote", Path(__file__).resolve().parents[1] / "src/colab_mcp/remote.py"
)
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)


class TestCommands(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = str(Path(tmp.name).resolve())

    def run_command(self, fn, **params):
        code, marker = remote.build_command(fn, **params)
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            exec(code.replace("/content", self.root), {})
        return remote.decode_result(
            SimpleNamespace(status="ok", stdout=stream.getvalue(), text_result=None),
            marker,
        )

    def test_chunk_roundtrip(self):
        path = "train's data.bin"

        def call(action, **kw):
            return self.run_command(remote.files, action=action, path=path, **kw)

        call("write", data="YWJj")
        with self.assertRaises(FileExistsError):
            call("write", data="ZA==")
        with self.assertRaises(ValueError):
            call("write", data="ZA==", offset=2)
        call("write", data="ZA==", offset=3)
        part = call("read", limit=2)
        self.assertFalse(part["eof"])
        rest = call("read", offset=part["next_offset"])
        self.assertEqual(
            base64.b64decode(part["base64"]) + base64.b64decode(rest["base64"]), b"abcd"
        )
        self.assertTrue(rest["eof"])

    def test_paths_and_bounds(self):
        (Path(self.root) / "link").symlink_to(Path(self.root).parent)
        for path in ("../outside", "/etc/passwd", "link/outside"):
            with self.assertRaises(ValueError):
                self.run_command(remote.files, action="read", path=path)
        with self.assertRaises(ValueError):
            self.run_command(remote.files, action="read", path="foo", limit=65537)

    def test_resources(self):
        self.assertIn("disk_bytes", self.run_command(remote.resources))

    def test_training_subprocess(self):
        for code, rc in [("print(42)", 0), ("raise SystemExit(3)", 3)]:
            job = self.run_command(remote.jobs, action="start", code=code)
            for _ in range(100):
                result = self.run_command(
                    remote.jobs, action="status", job_id=job["job_id"]
                )
                if "returncode" in result:
                    break
                time.sleep(0.05)
            self.assertEqual(result["returncode"], rc)
            if not rc:
                self.assertEqual(result["log"].strip(), "42")

    def test_missing_marker_is_not_success(self):
        with self.assertRaises(RuntimeError):
            remote.decode_result(
                SimpleNamespace(status="ok", stdout="", text_result=None), "tag"
            )


if __name__ == "__main__":
    unittest.main()
