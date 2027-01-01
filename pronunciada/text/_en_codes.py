"""Codes, fractions, clock minutes and web addresses inside an English sentence.

codes() adds to the plan that in_context() of en.py makes. It looks only at tokens beside a figure or a sign and at
web addresses: the article "a" and every other word stay as they are.
"""
from __future__ import annotations

import re

from .numbers import num2words

SITE = re.compile(r"(?<![\w.@])(?:www\.[\w-]+(?:\.[\w-]+)*|[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|io|co\.uk))(?![\w])|"
                  r"(?<=@)[\w-]+(?:\.[\w-]+)+")
SPELLED = {"edu": "e. d. u.", "io": "i. o.", "uk": "u. k.", "tv": "t. v.", "www": "w. w. w."}
MONTHS = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "aug": "august", "sep": "september", "sept": "september", "oct": "october",
          "nov": "november", "dec": "december"}
SQUARE_WORDS = {"mi": "miles", "ft": "feet", "in": "inches", "yd": "yards", "km": "kilometers", "m": "meters", "cm": "centimeters", "mm": "millimeters"}
STATES = {"AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas", "CA": "california", "CO": "colorado", "CT": "connecticut", "DE": "delaware", "FL": "florida",
          "GA": "georgia", "HI": "hawaii", "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa", "KS": "kansas", "KY": "kentucky", "LA": "louisiana", "ME": "maine",
          "MD": "maryland", "MA": "massachusetts", "MI": "michigan", "MN": "minnesota", "MS": "mississippi", "MO": "missouri", "MT": "montana", "NE": "nebraska", "NV": "nevada",
          "NH": "new hampshire", "NJ": "new jersey", "NM": "new mexico", "NY": "new york", "NC": "north carolina", "ND": "north dakota", "OH": "ohio", "OK": "oklahoma",
          "OR": "oregon", "PA": "pennsylvania", "RI": "rhode island", "SC": "south carolina", "SD": "south dakota", "TN": "tennessee", "TX": "texas", "UT": "utah", "VT": "vermont",
          "VA": "virginia", "WA": "washington", "WV": "west virginia", "WI": "wisconsin", "WY": "wyoming"}
WARS = {"WWI": "world war one", "WWII": "world war two", "WW1": "world war one", "WW2": "world war two"}
SQUARE = {"km": "square kilometers", "cm": "square centimeters", "mm": "square millimeters"}


DAYS = {"mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday", "thu": "thursday", "thur": "thursday", "thurs": "thursday",
        "fri": "friday", "sat": "saturday", "sun": "sunday"}
CAPITALS = {"LED": "l. e. d.", "LEDs": "l. e. d. s", "LA": "l. a.", "IT": "i. t.", "WHO": "w. h. o.", "AI": "a. i.", "ID": "i. d.", "IDs": "i. d. s"}
MILLIONS = {"k": "thousand", "m": "million", "mn": "million", "b": "billion", "bn": "billion", "t": "trillion", "tn": "trillion"}
MONEY = {"$": "dollars", "€": "euros", "£": "pounds"}
_DAY = "(?:Mon|Tues?|Wed|Thu(?:rs?)?|Fri|Sat|Sun)"


def _day(t, text: str, a: int, b: int) -> bool:
    """Is a word such as Mon, Sat or Sun the short form of a day here? Tues, Thurs and Fri are nothing else."""
    if t in ("Tue", "Tues", "Thu", "Thur", "Thurs", "Fri"):
        return True
    if t == "Sun" and re.search(r"\b(?:the|our|a|hot|rising) $", text[:a], re.I):
        return False
    return bool(re.match(rf"\.?,? ?\d|\. (?![A-Z])|\.?[–-]{_DAY}\b|\.? ?[/&] ?{_DAY}\b", text[b:]) or re.search(rf"\b{_DAY}\.? ?(?:[/&–-]|and|or|to) ?$", text[:a]))


_NO_STATE = frozenset("OK HI OH OR IN ME MD PA LA MS".split())          # words and titles first of all; a state after one of these towns
_TOWNS = re.compile(r"(?:Tulsa|Norman|Edmond|Oklahoma City|Honolulu|Hilo|Columbus|Cleveland|Cincinnati|Toledo|Akron|Dayton|Portland|Salem|Eugene|Bend|Indianapolis|Bloomington|Fort Wayne|South Bend|"
                    r"Bangor|Augusta|Baltimore|Annapolis|Bethesda|Rockville|Frederick|Philadelphia|Pittsburgh|Allentown|Erie|Scranton|New Orleans|Baton Rouge|Lafayette|Shreveport|Jackson|Biloxi), $")


def _state(code: str, before: str, after: str) -> bool:
    """Is a pair of capitals after a comma the state of the town before it?"""
    if not re.match(r"(?:\W|$)", after) or not re.search(r"\b[A-Z][a-z]+, $", before):
        return False
    return bool(re.match(r" \d{5}\b", after) or (_TOWNS.search(before) if code in _NO_STATE else not re.search(r"\b(?:Well|Yes|No|Oh|Hey|Mom|Dad|Sir|And|But|So|Then|Please|Thanks), $", before)))


def _shout(toks, i: int) -> bool:
    """Is a word beside toks[i] in capitals too (I LOVE IT so much)?"""
    return any(0 <= k < len(toks) and toks[k].kind == "word" and toks[k].text.isupper() and len(toks[k].text) > 1 for k in (i - 1, i + 1))


def _decimal(n: str) -> str:
    whole, _, rest = n.partition(".")
    return " ".join([num2words(int(whole), "en").replace(",", "")] + (["point"] + [num2words(int(d), "en") for d in rest] if rest else []))


def _part(n: int, d: int) -> list[str]:
    """3/4 -> three quarters."""
    word = {2: "half", 4: "quarter"}.get(d) or num2words(d, "en", "ordinal")
    many = {"half": "halves"}.get(word, word + "s")
    return [num2words(n, "en"), word if n == 1 else many]


def codes(toks, text: str, out: dict) -> None:
    size = len(toks)
    for i, t in enumerate(toks):
        a, b = t.span
        nxt = toks[i + 1] if i + 1 < size else None
        beside = nxt is not None and nxt.span[0] == b
        if t.kind == "word":
            if t.text in WARS:
                out[i] = ("say", WARS[t.text])
            elif t.text in CAPITALS and re.search("[a-z]{2}", text) and not _shout(toks, i):         # an IT job, the WHO; not in HOW IT WORKS
                out[i] = ("say", CAPITALS[t.text])
            elif re.fullmatch(f"{_DAY}[–-]{_DAY}", t.text):
                out[i] = ("say", " to ".join(DAYS[x.lower()] for x in re.split("[–-]", t.text)))
            elif t.text.rstrip(".").lower() in DAYS and t.text[0].isupper() and _day(t.text.rstrip("."), text, a, b - t.text.endswith(".")):
                out[i] = ("say", DAYS[t.text.rstrip(".").lower()])
            elif text[a - 1:a] in ("'", "’", "‘") and not text[a - 2:a - 1].isalnum() and t.text.lower() in ("em", "cause", "til", "bout", "round", "n", "tis", "twas", "kay") \
                    and text[b:b + 1] not in ("'", "’"):                                             # 'em, 'cause; but 'round' in quotes
                out[i] = ("say", "'" + t.text.lower())
            elif t.text.lower().rstrip(".") == "sq" and nxt and nxt.text.lower().rstrip(".") in SQUARE_WORDS and i and toks[i - 1].kind == "num":      # 5 sq mi
                out[i], out[i + 1] = ("say", "square"), ("say", SQUARE_WORDS[nxt.text.lower().rstrip(".")])
            elif t.text == "AT" and text[b:b + 2] == "&T" and not text[b + 2:b + 3].isalpha() and i + 2 < size:
                out[i], out[i + 1], out[i + 2] = ("say", "a. t."), ("say", "and"), ("say", "t.")
            elif t.text in STATES and _state(t.text, text[:a], text[b:]):                                          # Boston, MA
                out[i] = ("say", STATES[t.text])
            elif t.text in ("Ave", "Ct") and re.search(r"(?:\b[A-Z][a-z]+|\dth|\dst|\dnd|\drd|\b[NSEW]) $", text[:a]) and not text[b:].startswith(" Maria"):   # 5th Ave, 12 Oak Ct.
                out[i] = ("say", {"Ave": "avenue", "Ct": "court"}[t.text])
            elif t.text == "US" and any(c.islower() for c in text):                                  # the US, not "us"
                out[i] = ("say", "u. s.")
            elif t.text == "A" and re.match(r"-?\d|\([A-Z]\d", text[b:]):                             # A4, not "A 4-year-old"
                out[i] = ("say", "a.")
            elif beside and nxt.text == "2" and t.text in SQUARE and i not in out:                  # 2 million km2
                out[i], out[i + 1] = ("say", SQUARE[t.text]), ("drop", "")
                t.span, t.text = (a, b + 1), text[a:b + 1]
            elif t.text == "s" and i > 1 and text[a - 1:a] == "/" and toks[i - 1].text in ("m", "km") and toks[i - 2].kind == "num":
                out[i] = ("say", "per second")
            elif t.text[:1].isupper() and t.text.rstrip(".").lower() in MONTHS and re.match(r"\.? \d", text[a + len(t.text.rstrip(".")):]) \
                    and text[a + len(t.text.rstrip(".")):][:1] == ".":                              # Feb. 3
                out[i] = ("say", MONTHS[t.text.rstrip(".").lower()])
            continue
        if t.kind == "sym":
            if t.text == "°" and i and toks[i - 1].text == "1":
                out[i] = ("say", "degree")
            continue
        if out.get(i, ("",))[0] == "drop":
            continue
        if beside and nxt.text.lower() in MILLIONS and text[a - 1:a] in MONEY and re.fullmatch(r"\d+(?:\.\d+)?", t.text.replace(",", "")):      # $2.5B, $5m
            end = nxt.span[1]
            n = t.text.replace(",", "")
            out[i] = ("say", _decimal(n) + f" {MILLIONS[nxt.text.lower()]} {MONEY[text[a - 1]]}")
            out[i + 1] = ("drop", "")
            t.span, t.text = (a, end), text[a:end]
        elif re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3}){2,}", t.text):                                    # 1.000.000
            out[i] = ("say", num2words(int(t.text.replace(".", "")), "en").replace(",", ""))
        elif re.fullmatch("0[1-9]", t.text) and text[a - 1:a] == ":" and text[a - 2:a - 1].isdigit() and text[b:b + 1] != ":":      # 10:05
            out[i] = ("say", "oh " + num2words(int(t.text), "en"))
        elif beside is False and nxt and text[b:nxt.span[0]] == "/" and t.text.isdigit() and nxt.text.isdigit() and not nxt.ordinal:
            n, d, end = int(t.text), int(nxt.text), nxt.span[1]
            if 0 < n < d and (d <= 20 or d in (32, 64, 100)) and (n, d) not in ((9, 11), (7, 11)) and text[a - 1:a] not in ("/", "-", ":") \
                    and not re.match(r"[/\-:]?\d|/", text[end:]):
                whole = i > 0 and toks[i - 1].text.isdigit() and text[toks[i - 1].span[1]:a] == " " and len(toks[i - 1].text) < 4
                words = _part(n, d)
                if whole:                                                                           # 2 1/2
                    words = ["and"] + (["a", "half"] if (n, d) == (1, 2) else words)
                t.span, t.text = (a, end), text[a:end]
                out[i], out[i + 1] = ("say", " ".join(words)), ("drop", "")
    for i, t in enumerate(toks):                                    # -5 °C, #1
        a, b = t.span
        if t.kind != "num" or i in out or t.ordinal or not t.text.isdigit():
            continue
        minus = re.search(r"(?:^|[\s(])[-–−]$", text[:a]) and (text[a - 1] == "−" or re.match(r"\s?°|\sdegrees", text[b:]))
        if minus or re.search(r"(?:^|[\s(])#$", text[:a]):
            t.span, t.text = (a - 1, b), text[a - 1:b]
            out[i] = ("say", ("minus " if minus else "number ") + num2words(int(text[a:b]), "en").replace(",", ""))
    for m in SITE.finditer(text):                                   # www.google.com: the dots are said
        for i, t in enumerate(toks):
            a, b = t.span
            if t.kind != "word" or a < m.start() or b > m.end():
                continue
            said = SPELLED.get(t.text.lower(), t.text.lower())
            if a > m.start() and text[a - 1] == ".":
                t.span, t.text, said = (a - 1, b), text[a - 1:b], "dot " + said
            if said != t.text.lower():
                out[i] = ("say", said)
