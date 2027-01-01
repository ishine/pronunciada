"""Numbers that are read out one digit after the other: telephone numbers, codes with leading zeros, long serial numbers."""
from __future__ import annotations

import re

_RUN = re.compile(r"\d+")
_PLUS = re.compile(r"(?<![0-9A-Za-z_+])\+\d{1,3}(?:[ \u00a0.‑–/-]?\(?\d{1,5}\)?){1,6}(?![0-9A-Za-z_]|[.,]\d)")
# 555-1234, 212-555-1234, 010-1234-5678, 1-800-555-0199: the last group has four digits. Not 1990-1995 or 2020-01-15.
_HYPHENS = re.compile(r"(?<![0-9A-Za-z_.,/+-])(?:1[-‑–])?(?:\(\d{2,5}\) ?|\d{2,5}[-‑–])(?:\d{3,4}[-‑–])?\d{4}(?![0-9A-Za-z_/]|[-‑–]\d|[.,]\d)")
_DOTS = re.compile(r"(?<![0-9A-Za-z_.,/+-])\d{3}\.\d{3}\.\d{4}(?![0-9A-Za-z_/]|[.,-]\d)")
# 020 7946 0958, 0171/123 456, 06 12 34 56 78: the first group begins with a zero
_ZERO = re.compile(r"(?<![0-9A-Za-z_.,/+:-])\(?0\d{1,5}\)?(?:[ \u00a0./‑–-]\d{2,8}){1,5}(?![0-9A-Za-z_/]|[.,:-]\d)")
# 333 1234567, 347 123 4567: Italian mobile numbers; 612 345 678: Spanish and Polish ones, which groups of three do not tell from a number
_MOBILE = re.compile(r"(?<![0-9A-Za-z_.,/+:-])3[2-9]\d[ \u00a0./-](?:\d{6,7}|\d{3}[ \u00a0]\d{4}|\d{2}[ \u00a0]\d{2}[ \u00a0]\d{3})(?![0-9A-Za-z_/]|[.,:-]\d)")
_DATE = re.compile(r"[0-3]?\d([ ./‑–-])[01]?\d\1(?:\d\d|[12]\d{3})")
_PAIRS = re.compile(r"0\d(?:[ \u00a0.‑–-]\d\d){3,}")


def _long_enough(s: str) -> bool:
    return 7 <= sum(c.isdecimal() for c in s) <= 15


def _hyphens(s: str) -> bool:
    groups = _RUN.findall(s)
    if len(groups) == 2 and s[0] != "(":                    # 1990-1995, 100-1500: from one to the other, unless it begins with 0
        return groups[0][0] == "0" or len(groups[0]) in (3, 5) and groups[0][-2:] != "00" and groups[1][-2:] != "00"
    return True


def codes(text: str) -> tuple[set[tuple[int, int]], list[tuple[int, int]]]:
    """The runs of digits that are read one by one, and the numbers they are in with their signs (+49 30-...)."""
    runs: set[tuple[int, int]] = set()
    whole: list[tuple[int, int]] = []
    if not re.search(r"\d{3}|\b0\d", text):
        return runs, whole
    for pat, good in ((_PLUS, _long_enough), (_HYPHENS, lambda s: _long_enough(s) and _hyphens(s)), (_DOTS, _long_enough), (_MOBILE, _long_enough),
                      (_ZERO, lambda s: _long_enough(s) and not _DATE.fullmatch(s))):
        for m in pat.finditer(text):
            if not good(m[0]) or any(a < m.end() and m.start() < b for a, b in whole):
                continue
            whole.append(m.span())
            pairs = _PAIRS.fullmatch(m[0])                  # in pairs each pair is a number, the first one with its zero: zéro six, douze
            runs |= {(m.start() + r.start(), m.start() + r.end()) for r in _RUN.finditer(m[0]) if not pairs or r[0][0] == "0"}
    for m in _RUN.finditer(text):
        a, b = m.span()
        if any(x <= a and b <= y for x, y in whole) or re.search(r"\d[.,:/ \u00a0\u202f\u2009-]$", text[max(0, a - 2):a]) or re.match(r"[.,:/]\d", text[b:b + 2]):
            continue
        n = b - a
        if n > 2 and m[0][0] == "0" and m[0].strip("0") or 9 <= n and not m[0].endswith("000"):
            runs.add((a, b))
            whole.append((a, b))
    return runs, whole
