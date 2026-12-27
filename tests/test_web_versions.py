"""The browser page and the npm package name the version their language files were made with: an old file kept by a
browser next to a new speech model fails, so the name has to change with every release."""
import re
from pathlib import Path

import pytest

import pronunciada

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["cpp/wasm/app.js", "cpp/npm/index.mjs"])
def test_language_files_carry_the_package_version(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert re.search(r"\bDATA = '([^']+)'", text).group(1) == pronunciada.__version__
