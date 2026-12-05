"""The page's JavaScript must at least parse: a syntax error blanks the whole predictions page,
and nothing else in the suite runs the script."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def _scripts(path):
    """Bodies of the executable <script> tags (the embedded JSON data block is left out)."""
    html = path.read_text(encoding="utf-8")
    found = re.findall(r"<script([^>]*)>(.*?)</script>", html, re.S)
    return [body for attrs, body in found if "application/json" not in attrs]


@pytest.mark.skipif(NODE is None, reason="node is not installed, so the page JavaScript was NOT syntax-checked")
@pytest.mark.parametrize("page", ["docs/index.html", "src/site_template.html"])
def test_page_javascript_parses(page, tmp_path):
    scripts = _scripts(ROOT / page)
    assert scripts, f"no JavaScript found in {page}"
    for i, body in enumerate(scripts):
        js = tmp_path / f"script{i}.js"
        js.write_text(body, encoding="utf-8")
        r = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, f"{page}, script {i} does not parse:\n{r.stderr}"


def test_template_keeps_hidden_elements_hidden():
    """A class that sets `display` beats the browser's own rule for `hidden`, so the page needs a global one."""
    css = "".join(re.findall(r"<style>(.*?)</style>", (ROOT / "src/site_template.html").read_text(encoding="utf-8"), re.S))
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    assert re.search(r"(?:^|\})\s*\[hidden\]\s*\{\s*display\s*:\s*none\s*!important\s*;?\s*\}", css)
