"""Self-contained operations executed in a Colab kernel. No server filesystem access."""

import inspect
import json
import secrets


def resources():
    import os
    import shutil
    import subprocess
    import sys

    info = {
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "disk_bytes": shutil.disk_usage(".")._asdict(),
        "gpus": [],
    }
    try:
        import psutil

        info["memory_bytes"] = psutil.virtual_memory()._asdict()
    except ImportError:
        info["memory_bytes"] = None
    if shutil.which("nvidia-smi"):
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if query.returncode:
            info["gpu_error"] = query.stderr[:500]
        for row in query.stdout.splitlines() if not query.returncode else []:
            info["gpus"].append(
                dict(
                    zip(
                        ("name", "used_mib", "total_mib", "utilization_percent"),
                        row.split(", "),
                    )
                )
            )
    info["tpu_environment"] = any(
        os.getenv(k) for k in ("TPU_NAME", "COLAB_TPU_ADDR", "TPU_WORKER_ID")
    )
    return info


def files(action, path, data="", offset=0, limit=32768, overwrite=False):
    import base64
    import os
    from itertools import islice
    from pathlib import Path

    root = Path("/content").resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root) or offset < 0 or not 1 <= limit <= 65536:
        raise ValueError(
            "Use a path under /content, nonnegative offset and a limit of 1–65536."
        )
    if action == "list":
        entries = []
        for item in islice(target.iterdir(), offset, offset + min(limit, 200)):
            entries.append(
                {
                    "name": item.name,
                    "type": "link"
                    if item.is_symlink()
                    else "dir"
                    if item.is_dir()
                    else "file",
                }
            )
        return {"entries": entries, "next_offset": offset + len(entries)}
    if action == "mkdir":
        target.mkdir(exist_ok=True, parents=True)
        return {"path": str(target)}
    if action == "read":
        with target.open("rb") as stream:
            stream.seek(offset)
            chunk = stream.read(limit)
            return {
                "base64": base64.b64encode(chunk).decode(),
                "next_offset": stream.tell(),
                "eof": not stream.read(1),
            }
    if action != "write":
        raise ValueError("Unsupported file operation")
    chunk = base64.b64decode(data, validate=True)
    if len(chunk) > 65536:
        raise ValueError("Maximum chunk size is 65536 bytes")
    mode = "r+b" if offset else "wb" if overwrite else "xb"
    with target.open(mode) as stream:
        if offset and stream.seek(0, os.SEEK_END) != offset:
            raise ValueError("Append offset does not match current file size")
        stream.write(chunk)
        return {"path": str(target), "next_offset": stream.tell()}


def mount_drive():
    from google.colab import drive

    drive.mount("/content/drive")
    return {"path": "/content/drive"}


def jobs(action, job_id="", code="", tail_bytes=4096):
    import os
    import re
    import signal
    import subprocess
    import sys
    import threading
    import uuid
    from pathlib import Path

    root = Path("/content/.colab-mcp-jobs")
    root.mkdir(exist_ok=True, mode=0o700)
    if action == "list":
        return {
            "jobs": sorted(
                p.name for p in root.iterdir() if re.fullmatch("[0-9a-f]{32}", p.name)
            )
        }
    if action == "start":
        if not code.strip():
            raise ValueError("Supply Python code")
        job_id = uuid.uuid4().hex
        folder = root / job_id
        folder.mkdir(mode=0o700)
        (folder / "train.py").write_text(code, encoding="utf8")
        wrapper = (
            "import subprocess,sys,pathlib; p=pathlib.Path(sys.argv[1]); "
            "rc=subprocess.call([sys.executable,'-u',str(p/'train.py')]); "
            "(p/'rc.tmp').write_text(str(rc)); (p/'rc.tmp').replace(p/'rc')"
        )
        with (folder / "output.log").open("wb") as log:
            proc = subprocess.Popen(
                [sys.executable, "-c", wrapper, str(folder)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        threading.Thread(target=proc.wait, daemon=True).start()
        (folder / "pid").write_text(str(proc.pid))
        return {"job_id": job_id, "path": str(folder), "status": "started"}
    if not re.fullmatch("[0-9a-f]{32}", job_id) or not 1 <= tail_bytes <= 65536:
        raise ValueError("Invalid job ID or log length")
    folder = root / job_id
    pid = int((folder / "pid").read_text())
    result = {"job_id": job_id}
    if (folder / "rc").exists():
        result["returncode"] = int((folder / "rc").read_text())
        result["status"] = "completed" if result["returncode"] == 0 else "failed"
    else:
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            alive = os.fsencode(folder) in args and os.getpgid(pid) == pid
        except (FileNotFoundError, ProcessLookupError):
            alive = False
        result["status"] = "running" if alive else "stopped"
        if action == "cancel" and alive:
            os.killpg(pid, signal.SIGTERM)
            result["status"] = "termination_requested"
    with (folder / "output.log").open("rb") as log:
        log.seek(max(0, log.seek(0, 2) - tail_bytes))
        result["log"] = log.read(tail_bytes).decode(errors="replace")
    return result


def build_command(operation, **params):
    marker = "__colab_" + secrets.token_hex(12) + "__"
    body = (
        inspect.getsource(operation)
        + "\nimport json\n"
        + f"print({marker!r} + json.dumps({operation.__name__}(**{params!r})))"
    )
    return f"exec({body!r}, {{}})", marker


def decode_result(result, marker):
    if result.status == "error":
        raise RuntimeError(
            f"{result.error_name}: {result.error_value or result.stderr}"
        )
    for stream in (result.stdout, result.text_result):
        if stream and marker in stream:
            return json.loads(stream.split(marker, 1)[1].splitlines()[0])
    raise RuntimeError(
        "Missing operation result. Check output before repeating a write."
    )
