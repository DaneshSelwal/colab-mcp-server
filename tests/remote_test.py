"""Exercise the actual generated Colab code locally without requiring a Google account."""

import base64
import contextlib
import importlib.util
import io
import os
import stat
import sys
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

    def test_list_and_mkdir(self):
        made = self.run_command(remote.files, action="mkdir", path="a/b")
        self.assertTrue(Path(made["path"]).is_dir())
        (Path(self.root) / "a" / "f.txt").write_text("x")
        listing = self.run_command(remote.files, action="list", path="a")
        self.assertEqual(
            sorted((e["name"], e["type"]) for e in listing["entries"]),
            [("b", "dir"), ("f.txt", "file")],
        )
        self.assertEqual(listing["next_offset"], 2)
        page = self.run_command(remote.files, action="list", path="a", offset=1)
        self.assertEqual(len(page["entries"]), 1)

    def test_overwrite_and_bad_input(self):
        call = lambda **kw: self.run_command(remote.files, path="o.bin", **kw)  # noqa: E731
        call(action="write", data="YQ==")
        call(action="write", data="Yg==", overwrite=True)
        self.assertEqual((Path(self.root) / "o.bin").read_bytes(), b"b")
        with self.assertRaises(ValueError):
            call(action="delete")
        with self.assertRaises(ValueError):
            call(action="write", data="not base64!")
        with self.assertRaises(ValueError):
            call(action="read", offset=-1)

    def test_job_list_and_invalid_ids(self):
        job = self.run_command(remote.jobs, action="start", code="print(1)")
        listed = self.run_command(remote.jobs, action="list")
        self.assertIn(job["job_id"], listed["jobs"])
        for bad in ("", "../x", "A" * 32):
            with self.assertRaises(ValueError):
                self.run_command(remote.jobs, action="status", job_id=bad)
        with self.assertRaises(ValueError):
            self.run_command(remote.jobs, action="start", code="   ")

    @unittest.skipUnless(Path("/proc").is_dir(), "job liveness uses /proc (Linux)")
    def test_job_cancel_stops_process(self):
        job = self.run_command(
            remote.jobs, action="start", code="import time; time.sleep(60)"
        )
        for _ in range(100):
            status = self.run_command(
                remote.jobs, action="status", job_id=job["job_id"]
            )
            if status["status"] == "running":
                break
            time.sleep(0.05)
        self.assertEqual(status["status"], "running")
        cancelled = self.run_command(remote.jobs, action="cancel", job_id=job["job_id"])
        self.assertEqual(cancelled["status"], "termination_requested")
        for _ in range(100):
            final = self.run_command(remote.jobs, action="status", job_id=job["job_id"])
            if final["status"] != "running":
                break
            time.sleep(0.05)
        self.assertNotEqual(final["status"], "running")

    @unittest.skipIf(sys.platform == "win32", "uses a shell script as nvidia-smi")
    def test_gpu_rows_are_parsed(self):
        bin_dir = Path(self.root) / "bin"
        bin_dir.mkdir()
        fake = bin_dir / "nvidia-smi"
        fake.write_text("#!/bin/sh\necho 'Tesla T4, 300, 15360, 7'\n")
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        old = os.environ["PATH"]
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{old}"
        try:
            info = self.run_command(remote.resources)
        finally:
            os.environ["PATH"] = old
        self.assertEqual(
            info["gpus"],
            [
                {
                    "name": "Tesla T4",
                    "used_mib": "300",
                    "total_mib": "15360",
                    "utilization_percent": "7",
                }
            ],
        )

    def test_error_result_raises(self):
        with self.assertRaises(RuntimeError):
            remote.decode_result(
                SimpleNamespace(
                    status="error", error_name="X", error_value="boom", stderr=""
                ),
                "tag",
            )

    def test_missing_marker_is_not_success(self):
        with self.assertRaises(RuntimeError):
            remote.decode_result(
                SimpleNamespace(status="ok", stdout="", text_result=None), "tag"
            )


if __name__ == "__main__":
    unittest.main()
