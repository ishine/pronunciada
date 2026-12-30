"""The site's own web fonts: Geist, Geist Mono and Inter cut to the characters and weights the pages use.

    python scripts/graphics/make_fonts.py        # needs fonttools and brotli

Served from site/assets/fonts/, so no page waits for another host before it shows its text. The names of the files
carry a version: a changed font needs a new one, since browsers keep the old file.
"""
from __future__ import annotations

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

from common import ROOT, fonts

OUT = ROOT / "site/assets/fonts"
# Latin with its common accents, IPA, punctuation, arrows and math signs
TEXT = [*range(0x20, 0x7F), *range(0xA0, 0x100), *range(0x250, 0x2B0), 0x2C8, 0x2CC, 0x2D0, *range(0x300, 0x30A),
        *range(0x2010, 0x2028), 0x202F, 0x2030, 0x2032, 0x2033, 0x20AC, 0x2122, *range(0x2190, 0x2194), 0x2197, 0x2212, 0x2248, 0x2264, 0x2265]
MORE = [*range(0x100, 0x180), *range(0x370, 0x400), *range(0x400, 0x460), *range(0x1E00, 0x1F00)]   # read only by a page that has such a letter
CUTS = {
    "geist-1": ("Geist.ttf", {"wght": (300, 600)}, TEXT),
    "inter-1": ("Inter.ttf", {"wght": (400, 600), "opsz": (14, 32)}, TEXT),
    "inter-more-1": ("Inter.ttf", {"wght": (400, 600), "opsz": (14, 32)}, MORE),
    "geist-mono-1": ("GeistMono.ttf", {"wght": (400, 500)}, TEXT),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (file, axes, chars) in CUTS.items():
        font = TTFont(fonts() / file)
        options = subset.Options(layout_features=["kern", "liga", "calt", "ccmp", "mark", "mkmk", "locl", "tnum", "case"])
        cut = subset.Subsetter(options)
        cut.populate(unicodes=chars)
        cut.subset(font)
        font = instancer.instantiateVariableFont(font, axes)
        font.flavor = "woff2"
        font.save(OUT / f"{name}.woff2")
        print(name, f"{(OUT / f'{name}.woff2').stat().st_size / 1000:.0f} KB")
