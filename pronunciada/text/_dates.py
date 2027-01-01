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
_TIME = re.compile(r"(?<![\d.,/:€$£-])([01]?\d|2[0-4])\.([0-5]\d)(?![\d%°€$£]|[.,:/-]\d|\.(?= ?[a-zа-я])| ?(?:%|°|€|\$|£|[mk]?[gml]\b|[ck]m\b|mil|млн|мил|mld|млрд))")
# two figures after a dot are a time where the decimal sign is a comma; here beside one of these words, or as a full or a half hour
_NEAR = re.compile(r"(?:\b(?:v|ve|od|do|o|kl|klo|klokken|klokka|klockan|um|u|la|ora|orele|les|des|de|a|fins|om|van|tot|między|przed|po|około|kolem|před|okolo|pred|medzi|"
                   r"oko|prije|poslije|od|між|о|об|від|до|після|близько|в|във|от|към|около|между|след|преди|între|după|fra|til|ca|från|till|ved|i|og|och|en|și|та|і|и|a)\.?|[–-]) ?$", re.I)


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
    if decimal_comma:
        for m in _TIME.finditer(text):
            if not any(a < m.end() and m.start() < b for a, b, _ in edits) and len(m[2]) == 2 and (_NEAR.search(text[:m.start()])):
                edits.append((*m.span(), f"{m[1]}:{m[2]}"))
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
