"""Offline checks for Pages content, assets and controller registry parity."""

import ast
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

root = Path(__file__).resolve().parents[1]
docs = root / "docs"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if "id" in attr:
            assert attr["id"] not in self.ids, attr
            self.ids.add(attr["id"])
        for key in ("href", "src"):
            if key in attr:
                self.links.append(attr[key])


def check():
    pages = ("index.html", "guide.html")
    allowed = {*pages, ".nojekyll", "site.js", "style.css", "logo.svg"}
    assert {p.name for p in docs.iterdir()} == allowed
    for path in docs.iterdir():
        assert not path.is_symlink()
        assert not re.search(
            r"mcpProxyToken=|/Users/|/home/|BEGIN .*PRIVATE KEY|client_secret",
            path.read_text(),
        )
    parsed = {}
    for name in pages:
        parsed[name] = Page()
        parsed[name].feed((docs / name).read_text())
    link_count = 0
    for name, page in parsed.items():
        for link in page.links:
            link_count += 1
            url = urlsplit(link)
            if url.scheme:
                assert url.scheme == "https" and url.hostname, link
            elif url.path:
                assert url.path in allowed, link
                if url.fragment:
                    assert url.fragment in parsed[url.path].ids, link
            elif url.fragment:
                assert url.fragment in page.ids, (name, link)
    line = "uvx git+https://github.com/DaneshSelwal/colab-mcp-server"
    readme = (root / "README.md").read_text()
    for name, text in {
        "README.md": readme,
        **{name: (docs / name).read_text() for name in pages},
    }.items():
        clone = text.find("git clone")
        assert 0 < text.find(line) and (clone < 0 or text.find(line) < clone), name
        # The PyPI project colab-mcp belongs to someone else.
        assert not re.search(r"(?:uvx|pip install|tool install) colab-mcp(?!-server)", text), name
    # PyPI shows the README without the repository, so every link must be absolute.
    for link in re.findall(r"\]\(([^)\s]+)\)|(?:href|src)=\"([^\"]+)\"", readme):
        assert "".join(link).startswith("https://"), link
    html = (docs / "index.html").read_text()
    names = set()
    for filename in ("notebook_control.py", "operations.py"):
        tree = ast.parse((root / "src/colab_mcp" / filename).read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "self.mcp.tool":
                names.add(n.args[0].attr)
            if (
                isinstance(n, ast.For)
                and ast.unparse(n.target) == "fn"
                and isinstance(n.iter, ast.Tuple)
            ):
                names.update(item.attr for item in n.iter.elts)
    documented = re.findall(r"<dt>([a-z_]+)</dt>", html)
    assert names == set(documented) and len(names) == len(documented), names ^ set(
        documented
    )
    print(
        f"Checked {len(names)} controller tools, {link_count} links and {len(allowed)} static files"
    )


if __name__ == "__main__":
    check()
