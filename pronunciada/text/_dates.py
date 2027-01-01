"""Dates and times of day written with figures (15.08.1990, 8.30), for the languages of _rules.py. A date is read as if the month
were written out."""
from __future__ import annotations

import re

_MONTHS = {
    "nl": "januari februari maart april mei juni juli augustus september oktober november december",
    "sv": "januari februari mars april maj juni juli augusti september oktober november december",
    "da": "januar februar marts april maj juni juli august september oktober november december",
    "nb": "januar februar mars april mai juni juli august september oktober november desember",
    "pl": "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia",
    "cs": "ledna února března dubna května června července srpna září října listopadu prosince",
    "sk": "januára februára marca apríla mája júna júla augusta septembra októbra novembra decembra",
    "uk": "січня лютого березня квітня травня червня липня серпня вересня жовтня листопада грудня",
    "bg": "януари февруари март април май юни юли август септември октомври ноември декември",
    "hr": "siječnja veljače ožujka travnja svibnja lipnja srpnja kolovoza rujna listopada studenoga prosinca",
    "ro": "ianuarie februarie martie aprilie mai iunie iulie august septembrie octombrie noiembrie decembrie",
    "ca": "gener febrer març abril maig juny juliol agost setembre octubre novembre desembre",
    "el": "Ιανουαρίου Φεβρουαρίου Μαρτίου Απριλίου Μαΐου Ιουνίου Ιουλίου Αυγούστου Σεπτεμβρίου Οκτωβρίου Νοεμβρίου Δεκεμβρίου",
    "fi": "tammikuuta helmikuuta maaliskuuta huhtikuuta toukokuuta kesäkuuta heinäkuuta elokuuta syyskuuta lokakuuta marraskuuta joulukuuta",
    "tr": "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık",
    "id": "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember",
    "ms": "Januari Februari Mac April Mei Jun Julai Ogos September Oktober November Disember",
    "sw": "Januari Februari Machi Aprili Mei Juni Julai Agosti Septemba Oktoba Novemba Desemba",
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर",
    "th": "มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม",
    "ar": "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر",
    "vi": " ".join(f"tháng_{i}" for i in range(1, 13)),
}
_FORM = {"cs": "{d}. {m} {y}", "sk": "{d}. {m} {y}", "hr": "{d}. {m} {y}.", "da": "{d}. {m} {y}", "nb": "{d}. {m} {y}", "fi": "{d}. {m} {y}",
         "ca": "{d} {of}{m} de {y}", "vi": "{d} {m} năm {y}"}
_DATE = re.compile(r"(?<![\d.,/:-])(0?[1-9]|[12]\d|3[01])([./-])( ?)(0?[1-9]|1[0-2])\2\3([12]\d{3})(?![\d/]|[.,-]\d)")
_ISO = re.compile(r"(?<![\d.,/:-])((?:19|20)\d\d)-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])(?![\d/]|[.,-]\d)")
# 24.12. and 15.08.24, where the month stands after a dot. Not chapter 1.2. or version 3.10.
_DOTTED = frozenset("cs sk pl uk bg hr ro da nb fi tr".split())
_SHORT = re.compile(r"(?<![\d.,/:-])(0?[1-9]|[12]\d|3[01])\.( ?)(0?[1-9]|1[0-2])\.(?:\2(\d\d)(?![\d%°]|[.,:/-]\d)|(?! ?\d))")
_PART = re.compile(r"(?:kap\w*|verz\w*|wersj\w*|versi\w*|rozdz\w*|odst\w*|bod\w*|art|pkt|punkt\w*|poglavlj\w*|točk\w*|глав\w*|розділ\w*|пункт\w*|верс\w*|cap\w*|kapit\w*|afsnit|avsnitt|§)\.? ?$", re.I)
# words for a figure, a table, an exercise or an article, whose numbers are no dates either
_LISTED = re.compile(r"(?:obr\w*|rys\w*|slik\w*|slic\w*|tab\w*|taulu\w*|kuv\w*|fig\w*|рис\w*|табл\w*|фиг\w*|şekil|tablo|bölüm|madde|örnek|člán\w*|článk\w*|člank\w*|člen\w*|чл|т|п|точк\w*|впр\w*|упр\w*|"
                     r"cvič\w*|příkl\w*|prík\w*|zadat\w*|tehtäv\w*|kohda\w*|luvu\w*|opgave|oppgave|exerc\w*|punct\w*|lekc\w*|alıştırma)\.? ?$", re.I)
_CLOCK = re.compile(r"(?:^|(?<=[^\w.]))(?:kl|klo|klokken|klokka|klockan|kello|godz\w*|ora|orele|saat|hod\w*|a les|les)\.? ?$", re.I)
_TIME = re.compile(r"(?<![\d.,/:€$£-])((?:[01]?\d|2[0-3])\.[0-5]\d|24\.00)(?!\d|[.,:/-]\d|\.(?= ?[a-zа-я]))")
# Two figures after a dot are a time where the decimal sign is a comma: after a word for the clock, after another time, or, where they
# are a full, half or quarter hour of the day, after one of these words (od 8.00 do 16.30; not od 2.50)
_NEAR = re.compile(r"(?:^|(?<=[^\w.]))(?:v|ve|od|do|um|u|la|des|de|fins|om|van|tot|między|przed|po|około|kolem|před|okolo|pred|medzi|"
                   r"oko|prije|poslije|від|між|до|після|близько|з|із|у|в|във|от|към|около|между|след|преди|între|după|fra|til|ca|från|till|ved|mellan|mellem|mellom|før|efter|etter|innan)\.? ?$", re.I)
_AT = re.compile(r"(?:^|(?<=[^\w.]))(?:o|о|об)\.? ?$", re.I)          # at 8.10, but also: by 1.50
_ROUND = re.compile(r"(?:0?[5-9]|1\d|2[0-4])\.[0-5][05]")
_OF_DAY = re.compile(r"(?:0?[5-9]|1[0-2])\.(?:00|15|30|45)|(?:1[3-9]|2[0-4])\.[0-5][05]")
_ON = re.compile(r"(?:^| )(?:a|i|og|och|en|și|та|і|и|até|až|do|to|til|till|tot|до)? ?[–-]? ?$", re.I)
# ... and not with a price or a measure behind it, also behind the second of two: od 1.50 do 2.25 Kč
_MEASURE = re.compile(r"(?:\.)?(?:\s*(?:[–-]|\w{1,4})\s*\d+(?:[.,]\d+)?)?\s*(?:%|°|€|\$|£|₴|₺|(?:zł|kč|kr|лв|грн|lei|leu|ron|huf|ft|eur|usd|gbp|dkk|nok|sek|czk|pln|km|kg|cm|mm|m|g|l|ml|mil|млн|млрд|мил|mld|mln|mrd|км|кг|см|мм|"
                      r"(?:euro|dolar|dollar|pund|punt|złot|zlot|korun|kron|kun|гривен|гривн|лев|лей|долар|євро|евро|met(?:e?r|re)|kilom|kilog|kilo|centi|mili|lit(?:e?r|re)|gram|метр|літр|литр|кілом|килом|кілогр|килогр|грам|procent|процент|"
                      r"відсотк|milion|miljon|million|мільйон|милион|bod|poäng|poeng|hodnot|sekund|секунд|ton|тон)\w*)\b)", re.I)


def _a_date(m: re.Match, text: str) -> bool:
    """Whether 24.12. or 15.08.24 is a date: a number after a name (Windows 8.1.), in a list (1. 2. 3.) or beside a figure (obr. 1.1.) is not."""
    before, after = text[:m.start()], text[m.end():]
    if _PART.search(before) or _LISTED.search(before) or re.search(r"\d\. ?$", before):
        return False
    w = re.search(r"([^\s(]+) $", before)
    if w and any(c.isupper() for c in w[1]) and not (len(w[1]) < 5 and w[1][1:].islower() and re.fullmatch(r"(?:.*[.!?:] )?", before[:w.start()], re.S)):       # Dne 24.12. begins a sentence
        return False
    if m[4]:
        return True
    if _CLOCK.search(before) or _AT.search(before) or re.match(r" ?\d", after):
        return False
    return bool(re.match(r" ?[,;)–-]| [^\W\d_A-ZÀ-ÖØ-ÞА-ЯІЇЄҐČŠŽŘĎŤŇ]", after)) or int(m[1]) > 12 or m[1][0] == "0" or m[3][0] == "0"


def _times(text: str) -> list[tuple[int, int, str]]:
    """The times of day written with a dot, as (start, end, with a colon)."""
    out: list[tuple[int, int, str]] = []
    for m in _TIME.finditer(text):
        before = text[:m.start()]
        after_one = bool(out) and bool(_ON.fullmatch(text[out[-1][1]:m.start()]))
        if (after_one or _CLOCK.search(before) or _NEAR.search(before) and _OF_DAY.fullmatch(m[1])
                or _AT.search(before) and _ROUND.fullmatch(m[1])) and not _MEASURE.match(text[m.end():]):
            out.append((*m.span(), m[1].replace(".", ":")))
    return out


def written_out(text: str, lang: str, decimal_comma: bool) -> tuple[str, list[tuple[int, int, int, int]]]:
    """`text` with its dates in words and its times with a colon, and the places that changed: (start, end) there and here."""
    if lang not in _MONTHS or not re.search(r"\d[./-] ?\d", text):
        return text, []
    names, edits = [m.replace("_", " ") for m in _MONTHS[lang].split()], []
    for m in _DATE.finditer(text):
        month = names[int(m[4]) - 1]
        edits.append((*m.span(), _FORM.get(lang, "{d} {m} {y}").format(d=int(m[1]), m=month, y=m[5], of="d'" if month[0] in "ao" else "de ")))
    for m in _ISO.finditer(text):
        month = names[int(m[2]) - 1]
        edits.append((*m.span(), _FORM.get(lang, "{d} {m} {y}").format(d=int(m[3]), m=month, y=m[1], of="d'" if month[0] in "ao" else "de ")))
    if decimal_comma and lang in _DOTTED:
        last = None                              # the end of the last one that was no date: points 2.3. and 2.4.
        for m in _SHORT.finditer(text):
            if not _a_date(m, text) or last is not None and _ON.fullmatch(text[last:m.start()]):
                last = m.end()
            elif not any(a < m.end() and m.start() < b for a, b, _ in edits):
                form = _FORM.get(lang, "{d} {m} {y}")
                edits.append((*m.span(), (form if m[4] else form.split(" {y}")[0]).format(d=int(m[1]), m=names[int(m[3]) - 1], y=m[4])))
    if decimal_comma:
        edits += [e for e in _times(text) if not any(a < e[1] and e[0] < b for a, b, _ in edits)]
    edits.sort()
    out, places, at = "", [], 0
    for a, b, new in edits:
        out += text[at:a]
        places.append((len(out), len(out) + len(new), a, b))
        out += new
        at = b
    return out + text[at:], places


def back(toks: list, places: list, text: str) -> list:
    """The tokens of the written-out text as tokens of `text`: what was one date is one token again."""
    out: list = []
    for t, (a, b), words, *_ in toks:
        move, at = 0, None
        for x, y, p, q in places:
            if a < y and x < b:
                at = (p, q)
                break
            if x >= b:
                break
            move = q - y
        if at is None:
            out.append((t, (a + move, b + move), words))
        elif out and out[-1][1] == at:
            out[-1] = (out[-1][0], at, (out[-1][2] or []) + (words or []))
        else:
            out.append((text[slice(*at)], at, words))
    return out
