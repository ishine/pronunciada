"""Put the ready-made examples of the browser demo beside the page: recordings with their saved scores.

    python scripts/add_demo_examples.py DEST        # DEST holds sentences.json (scripts/make_cpp_demo.py)

Each example's sentence goes to the front of its language's list, so a visitor can read the same sentence and
compare. The recordings come from site/samples/ and, for the languages that page does not have, from
cpp/wasm/examples/ (FLEURS, CC BY 4.0). All of them are published with their scores.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from make_targets import target_for

ROOT = Path(__file__).resolve().parents[1]
# (name, title of the result, what a listener should know)
EXAMPLES = (
    ("en-learner-1", "A learner of English", "Human raters marked the /l/ missing from “float”."),
    ("en-clean", "A learner of English", "Human raters found no mistake."),
    ("zh-learner-1", "A learner of Mandarin", "Human raters marked the tone of 口."),
    ("de-native", "A native speaker of German", ""),
    ("es-native", "A native speaker of Spanish", ""),
    ("fr-native", "A native speaker of French", ""),
    ("it-native", "A native speaker of Italian", ""),
    ("ja-native", "A native speaker of Japanese", ""),
    ("ko-native", "A native speaker of Korean", ""),
    ("pt-native", "A native speaker of Portuguese", ""),
    ("ru-native", "A native speaker of Russian", ""),
)
KEEP = ("text", "prob", "start", "end", "ipa", "omitted", "phones", "syllables", "words", "scores", "tone_expected", "tone_prob")


def slim(x):
    """The parts of a result the page shows, with three decimals."""
    if isinstance(x, dict):
        return {k: slim(v) if k != "scores" else v for k, v in x.items() if k in KEEP}
    if isinstance(x, list):
        return [slim(v) for v in x]
    return round(x, 3) if isinstance(x, float) else x


def add(dest: Path) -> None:
    page = json.loads((dest / "sentences.json").read_text(encoding="utf-8"))
    (dest / "examples").mkdir(exist_ok=True)
    by_lang = {L["lang"]: L for L in page["languages"]}
    for L in page["languages"]:
        L["sentences"] = [s for s in L["sentences"] if "example" not in s]
    for name, who, note in reversed(EXAMPLES):
        src = next(d / f"{name}.json" for d in (ROOT / "site/samples", ROOT / "cpp/wasm/examples") if (d / f"{name}.json").exists())
        saved = json.loads(src.read_text(encoding="utf-8"))
        lang, text = saved["meta"]["lang"], saved["meta"]["text"]
        text += "" if text[-1] in ".。?!" else "。" if lang in ("zh", "ja") else "."
        L = by_lang[lang]
        L["sentences"] = [s for s in L["sentences"] if s["text"] != text]
        L["sentences"].insert(0, {"text": text, "target": target_for(text, lang), "example": {"id": name, "who": who, "note": note}})
        (dest / "examples" / f"{name}.json").write_text(json.dumps(slim(saved["result"]), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        shutil.copyfile(src.with_suffix(".mp3"), dest / "examples" / f"{name}.mp3")
    (dest / "sentences.json").write_text(json.dumps(page, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    add(Path(sys.argv[1]))
