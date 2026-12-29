"""The same sentence typed another way must be read the same: with quotation marks, other spaces, a mark at the end or
in capitals. The rules that read numbers, short forms and names look at the characters around a word, so a new rule can
break one of these without any test of its own noticing."""
import re

import pytest

from pronunciada.text import get_g2p, prepare_text

SENTENCES = {
    "ar": "هذا الكتاب جديد ومفيد جدا.", "bg": "Утре отиваме на разходка в планината.", "ca": "Demà anirem a la muntanya amb el gos.",
    "cs": "Zítra pojedeme na výlet do hor.", "da": "I morgen tager vi en tur til stranden.",
    "de": "Morgen fahren wir mit dem Zug in die Berge.", "el": "Αύριο θα πάμε μια βόλτα στο βουνό.",
    "en": "Tomorrow we are going to the mountains with the dog.", "es": "Mañana vamos a la montaña con el perro.",
    "fi": "Huomenna menemme koiran kanssa metsään.", "fil": "Bukas pupunta kami sa bundok kasama ang aso.",
    "fr": "Demain nous allons marcher dans la montagne.", "he": "מחר ניסע לטיול של שלושה ימים.", "hi": "कल हम पहाड़ों पर घूमने जाएंगे।",
    "hr": "Sutra idemo na izlet i vi idete s nama.", "hu": "Holnap a barátaimmal a hegyekbe megyek.",
    "id": "Besok kami pergi ke gunung bersama anjing.", "it": "Domani andiamo in montagna con il cane.",
    "ja": "明日は友達と山に行きます", "ko": "내일 우리는 산에 올라갑니다.", "ms": "Esok kami pergi ke gunung bersama kawan.",
    "nb": "I morgen skal vi gå en tur i skogen.", "nl": "Morgen gaan wij met de hond naar het bos.",
    "pl": "Jutro jedziemy z psem w góry.", "pt": "Amanhã vamos à montanha com o cachorro.",
    "ro": "Mâine mergem la munte cu un prieten.", "ru": "Завтра мы поедем в горы с собакой.",
    "sk": "Zajtra pôjdeme na výlet do hôr.", "sv": "I morgon ska vi gå en tur i skogen.",
    "sw": "Kesho tutakwenda mlimani pamoja na rafiki.", "th": "พรุ่งนี้เราจะไปเที่ยวภูเขา", "tr": "Yarın köpekle birlikte dağa gidiyoruz.",
    "uk": "Завтра ми поїдемо в гори з собакою.", "vi": "Ngày mai chúng tôi sẽ đi leo núi.", "zh": "明天我们要去山上玩。"}
UNSPACED = ("zh", "ja", "th")
MARK = "\u0300-\u0fff"


def _each(a, b):
    return lambda t: " ".join(re.sub(rf"^([\w{MARK}]+)", lambda m: a + m[1] + b, w) for w in t.split(" "))


WAYS = {"double quotes": lambda t: f"\u201c{t}\u201d", "single quotes": lambda t: f"'{t}'", "curly quotes": lambda t: f"\u2018{t}\u2019",
        "dash": lambda t: f"- {t}", "emoji": lambda t: t + " \u2764\ufe0f", "space at the end": lambda t: t + " ", "new line": lambda t: t + "\n",
        "invisible": lambda t: "\u200b" + t + "\ufeff", "exclamation": lambda t: t.rstrip(".\u3002\u0964") + "!"}
SPACED = {"no-break spaces": lambda t: t.replace(" ", "\u00a0"), "two spaces": lambda t: t.replace(" ", "  "), "tabs": lambda t: t.replace(" ", "\t"),
          "each word in single quotes": _each("'", "'"), "each word in curly quotes": _each("\u2018", "\u2019"),
          "each word in double quotes": _each("\u201c", "\u201d")}


@pytest.mark.parametrize("lang", sorted(SENTENCES))
def test_typed_another_way(lang):
    pytest.importorskip({"ja": "pyopenjtalk", "zh": "jieba"}.get(lang, "json"))
    g2p, text = get_g2p(lang), SENTENCES[lang]

    def read(t):
        r = g2p(prepare_text(t, lang))
        return [[p.ipa for p in r.phones[slice(*w.phones)]] for w in r.words]

    ways = dict(WAYS, **({} if lang in UNSPACED else SPACED))
    if text.upper() != text:
        ways["capitals"] = lambda t: (t.replace("i", "\u0130") if lang == "tr" else t).upper()
    was = read(text)
    assert was
    assert {n: read(f(text)) for n, f in ways.items() if read(f(text)) != was} == {}
