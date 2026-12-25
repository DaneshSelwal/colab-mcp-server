"""Check the metadata of the built wheel: name, version, author, licence and links.

Usage: python3 scripts/check_package.py DIST_FOLDER
"""

import re
import sys
import zipfile
from email.parser import Parser
from pathlib import Path

import tomllib

project = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
)["project"]


def check(dist):
    (wheel,) = Path(dist).glob("*.whl")
    (sdist,) = Path(dist).glob("*.tar.gz")
    stem = f"colab_mcp_server-{project['version']}"
    assert sdist.name == f"{stem}.tar.gz", sdist
    assert wheel.name == f"{stem}-py3-none-any.whl", wheel
    with zipfile.ZipFile(wheel) as archive:
        info = f"{stem}.dist-info"
        meta = Parser().parsestr(archive.read(f"{info}/METADATA").decode())
        assert archive.read(f"{info}/licenses/LICENSE")
        code = [n for n in archive.namelist() if not n.startswith(info)]
        assert code and all(n.startswith("colab_mcp/") for n in code), code
    assert meta["Name"] == "colab-mcp-server"
    assert meta["Author"] == "Danesh Selwal"
    assert meta["License-Expression"] == "Apache-2.0"
    for field in ("Author-email", "Maintainer", "Maintainer-email"):
        assert field not in meta, field
    readme = meta.get_payload()
    assert not re.search(r"[\w.+-]+@(google|gmail)\.com", str(meta))
    assert "googlecolab/colab-mcp" in readme and "not affiliated" in readme
    assert len(meta.get_all("Project-URL")) == len(project["urls"])
    print(f"{wheel.name}: {len(code)} modules, author {meta['Author']}, no email")


if __name__ == "__main__":
    check(sys.argv[1])
