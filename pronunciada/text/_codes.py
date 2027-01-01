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
_DATE = re.compile(r"[0-3]?\d([./‑–-])[0-3]?\d\1(?:\d\d|[12]\d{3})(?![./‑–-]?\d)|[0-3]?\d [01]?\d [12]\d{3}(?! ?\d)")          # 03/25/2024, also with more numbers after it
# a number of three or more groups, or of two, after a word for a telephone: call 345 6789, llámame al 612 345 678
_CUE = re.compile(r"\bphone|telephone|\bcall|dial|\btel\b|\bring\b|text me|hotline|telefonní číslo|telefónne číslo|telefon|telef|teléf|móvil|celular|ll[aá]m|número|numero|cellulare|chiamami|chiamare|chiamate|chiamaci|chiama il|appelez|appeler|appelle le|portable|numéro|"
                  r"ligu|ligar|handy|rufnummer|anruf|\bruf|nummer|звон|телефон|номер|zadzwo|dzwoń|numer|volej|telefón|전화|번호|電話|番号|电话|號碼|号码|拨打|致电|手机", re.I)
_GROUPS = re.compile(r"(?<![0-9A-Za-z_.,/+:-])\d{2,4}(?:[ \u00a0-]\d{2,4}){1,5}(?![0-9A-Za-z_/]|[.,:-]\d)")
# +7 912 345-67-89, 8 (912) 345 67 89
_RUSSIAN = re.compile(r"(?<![0-9A-Za-z_.,/+:-])8[ \u00a0-]?\(?\d{3}\)?[ \u00a0-]\d{3}[ \u00a0-]\d\d[ \u00a0-]\d\d(?![0-9A-Za-z_/]|[.,:-]\d)")


def as_number(group: str) -> list[str]:
    """A group of a telephone number as a number, with its zeros before it: 912, zéro six, douze."""
    rest = group.lstrip("0")
    return ["0"] * (len(group) - len(rest)) + ([rest] if rest else [])


# 01/05-07/05, 01.05.24-07.05.24, 09.00-18.00: from one date or time to the other
_SPAN = re.compile(r"[0-3]?\d([./])[0-5]\d(?:\1\d\d(?:\d\d)?)? ?[-‑–] ?[0-3]?\d\1[0-5]\d(?:\1\d\d(?:\d\d)?)?")


def _after_cue(before: str) -> str | None:
    """What stands between the last word for a telephone and the number, None when there is none near."""
    last = None
    for last in _CUE.finditer(before):
        pass
    gap = before[last.end():] if last else ""
    return gap if last and len(gap) < 26 and not re.search(r"[\d!?]|(?<!^)\.", gap) else None


def _a_number(s: str, gap: str, after: str) -> bool:
    """12 345 678, 12 500 000: a number in groups of three, not a telephone number. 612 345 678 is one right after the word for it."""
    return bool(re.fullmatch(r"\d{1,3}(?:[ \u00a0]\d{3}){2,}", s)) and (
        len(s) != 11 or s.endswith("000") or len(gap) > 8 or bool(re.match(r" (?!(?:or|oder|o|ou|lub|albo|nebo|alebo|ili|или|або|і|i|a|y|e|et|and|und|en|og|och)\b)[^\W\d_]{3,}", after)))


def _long_enough(s: str) -> bool:
    return 7 <= sum(c.isdecimal() for c in s) <= 15


def _hyphens(s: str) -> bool:
    groups = _RUN.findall(s)
    if len(groups) == 2 and s[0] != "(":                    # 1990-1995, 100-1500: from one to the other, unless it begins with 0
        a, b = groups
        if len(a) == 3 and a != "555" and int(a) < int(b) < 3000:             # 960-1279, pages 985-1012
            return a[0] == "0"
        if a[0] != "0" and a[-1] == b[-1] == "0" and int(a) < int(b):          # 250-3250 calories
            return False
        return a[0] == "0" or len(a) in (3, 5) and a[-2:] != "00" and b[-2:] != "00"
    return True


def codes(text: str) -> tuple[set[tuple[int, int]], list[tuple[int, int]]]:
    """The runs of digits that are read one by one, and the numbers they are in with their signs (+49 30-...)."""
    runs: set[tuple[int, int]] = set()
    whole: list[tuple[int, int]] = []
    if not re.search(r"\d{3}|\b0\d", text):
        return runs, whole
    for pat, good in ((_PLUS, _long_enough), (_HYPHENS, lambda s: _long_enough(s) and _hyphens(s)), (_DOTS, _long_enough), (_MOBILE, _long_enough),
                      (_ZERO, lambda s: _long_enough(s) and not _DATE.match(s) and not _SPAN.match(s)), (_RUSSIAN, _long_enough),
                      (_GROUPS, lambda s: _long_enough(s) and not _DATE.match(s) and not re.fullmatch(r"(?:1\d|20)\d\d[ -](?:1\d|20)\d\d", s))):        # not 1990-1995
        for m in pat.finditer(text):
            gap = _after_cue(text[:m.start()]) if pat is _GROUPS else None
            if not good(m[0]) or pat is _GROUPS and (gap is None or _a_number(m[0], gap, text[m.end():])) or any(a < m.end() and m.start() < b for a, b in whole):
                continue
            whole.append(m.span())
            runs |= {(m.start() + r.start(), m.start() + r.end()) for r in _RUN.finditer(m[0])}
    for m in _RUN.finditer(text):
        a, b = m.span()
        if any(x <= a and b <= y for x, y in whole) or re.search(r"\d[.,:/ \u00a0\u202f\u2009-]$", text[max(0, a - 2):a]) or re.match(r"[.,:/]\d", text[b:b + 2]):
            continue
        n = b - a
        if n > 2 and m[0][0] == "0" and m[0].strip("0") or 9 <= n and not m[0].endswith("000"):
            runs.add((a, b))
            whole.append((a, b))
    return runs, whole
