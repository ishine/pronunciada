"""The npm package scores like the Python package: python cpp/npm/test/like_python.py [--published]

Run in the repository after cpp/build-wasm-simd.sh and `npm pack` in cpp/npm. The speech model and the language files are
made here from the same source. --published also checks that the language files which the package downloads are those of
this version: they have to be uploaded before the package is published.
"""
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pronunciada  # noqa: E402
from pronunciada.audio import load_audio  # noqa: E402
from pronunciada.core import phones_for, score_phones  # noqa: E402

SAMPLES = {"en": "en-learner-1", "es": "es-native", "fr": "fr-native", "de": "de-native", "ko": "ko-native"}


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        (d / "samples").mkdir()
        run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        run("scripts/export_model.py", "--out", d)
        want = {}
        for lang, name in SAMPLES.items():
            run("scripts/export_cpp_bundle.py", "--lang", lang, "--out", d / "models")
            text = json.loads((ROOT / f"site/samples/{name}.json").read_text(encoding="utf-8"))["meta"]["text"]
            wav, target = load_audio(ROOT / f"site/samples/{name}.mp3"), phones_for(text, lang)
            sf.write(d / f"samples/{lang}.wav", wav, 16000, subtype="FLOAT")
            (d / f"samples/{lang}.target.json").write_text(json.dumps(target, ensure_ascii=False), encoding="utf-8")
            want[lang] = [w.prob for w in score_phones(wav, 16000, target, lang).words]
        out = subprocess.run(["node", "cpp/npm/test/node.mjs", d, *SAMPLES], check=True, cwd=ROOT, stdout=subprocess.PIPE, text=True).stdout
        got = json.loads(out.strip().splitlines()[-1])
    for lang, words in want.items():
        assert len(words) == len(got[lang]["words"]), lang
        off = max(abs(a - b) for a, b in zip(words, got[lang]["words"]))
        print(f"{lang}: {len(words)} words, at most {off:.3f} apart")
        assert off < 0.1, lang  # another processor rounds the 8-bit networks differently
    if "--published" in sys.argv:
        files = re.search(r"export const FILES = '(.+?)'", (ROOT / "cpp/npm/index.mjs").read_text(encoding="utf-8")).group(1)
        for lang in ("en", "zh"):
            with urllib.request.urlopen(f"{files}pronunciada-{lang}.bin?v={pronunciada.__version__}") as r:
                assert pronunciada.__version__.encode() in r.read(), f"the {lang} file at {files} is of another version: upload the new ones first"
        print("the language files online are of", pronunciada.__version__)


if __name__ == "__main__":
    main()
