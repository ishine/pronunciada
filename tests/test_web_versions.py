"""The browser page and the npm package name the version their language files were made with: an old file kept by a
browser next to a new speech model fails, so the name has to change with every release."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import pronunciada

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["cpp/wasm/app.js", "cpp/npm/index.mjs"])
def test_language_files_carry_the_package_version(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert re.search(r"\bDATA = '([^']+)'", text).group(1) == pronunciada.__version__


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_only_files_of_earlier_versions_are_dropped(tmp_path):
    """An address without a version, as index.d.ts names them, was dropped as soon as a second language was loaded, so that
    a page with two languages downloaded both on every visit."""
    code = (ROOT / "cpp/npm/index.mjs").read_text(encoding="utf-8")
    code = re.sub(r"^import createPronunciadaModule .*$", "const createPronunciadaModule = null;", code, flags=re.M)
    (tmp_path / "index.mjs").write_text(code + "\nexport { prune, MODEL, DATA, EARLIER };\n", encoding="utf-8")
    (tmp_path / "run.mjs").write_text("""
        import { prune, FILES, MODEL, DATA, EARLIER } from './index.mjs';
        const stay = [MODEL, EARLIER + 'models-2/pronunciada-en.bin', FILES + 'pronunciada.onnx', FILES + 'pronunciada-en.bin', `${FILES}pronunciada-de.bin?v=${DATA}`, 'https://example.com/a.bin?v=1'];
        const go = [`${FILES}pronunciada-en.bin?v=1.9.9`, EARLIER + 'models-2/pronunciada-en.bin?v=2.0.0', EARLIER + 'models/pronunciada-en.bin?v=1.6.0', EARLIER + 'models/model.onnx'];
        const used = `${FILES}pronunciada-fr.bin?v=0`;
        let kept = [...stay, ...go, used];
        globalThis.caches = { open: async () => ({ keys: async () => kept.map((url) => ({ url })), delete: async (r) => { kept = kept.filter((u) => u !== r.url); } }) };
        await prune([used, new Uint8Array(1)]);
        if (JSON.stringify(kept) !== JSON.stringify([...stay, used])) { console.error(kept); process.exit(1); }
    """, encoding="utf-8")
    subprocess.run(["node", str(tmp_path / "run.mjs")], check=True, timeout=60)


def test_the_page_hears_long_recordings_in_the_windows_of_the_core():
    page, core = ((ROOT / f).read_text(encoding="utf-8") for f in ("cpp/wasm/pronunciada.js", "cpp/pronunciada/csrc/pronunciation-acoustic-model.cc"))
    assert re.search(r"WINDOW = (\d+), AROUND = (\d+)", page).groups() == re.search(r"kWindowRows = (\d+), kContextRows = (\d+)", core).groups()
    assert int(re.search(r"rows <= (\d+)\)", page).group(1)) == int(re.search(r"kMaxRows = (\d+)", core).group(1))
