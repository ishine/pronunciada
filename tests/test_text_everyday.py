"""Everyday text that was read into the wrong sounds: numbers that are codes, money, the pronoun I, characters with two readings."""
import pytest

from pronunciada.text import get_g2p
from pronunciada.text._codes import codes


def said(lang, text):
    r = get_g2p(lang)(text)
    return ["".join(p.ipa for p in r.phones[slice(*w.phones)]) for w in r.words]


def word(lang, text, k):
    return said(lang, text)[k]


@pytest.mark.parametrize("text, digits", [
    ("Call 555-1234 now", ["555", "1234"]), ("212-555-0187", ["212", "555", "0187"]), ("1-800-555-0199", ["1", "800", "555", "0199"]),
    ("(212) 555-0187", ["212", "555", "0187"]), ("+44 20 7946 0958", ["44", "20", "7946", "0958"]), ("code 0151", ["0151"]),
    ("06 12 34 56 78", ["06"]), ("010-1234-5678입니다", ["010", "1234", "5678"]), ("电话13812345678。", ["13812345678"]),
    ("612345678", ["612345678"]), ("Agent 007", ["007"]),
    # not codes
    ("1990-1995", []), ("100-1500 people", []), ("2020-01-15", []), ("21-15", []), ("10 000", []), ("1,000,000", []), ("08:30", []),
    ("0.05", []), ("1000000000", []), ("05.06.2024", []), ("05/06/2024", []), ("05 06 2024", []), ("3.1415", []), ("1/2", []), ("10-20", [])])
def test_which_numbers_are_read_digit_by_digit(text, digits):
    runs, whole = codes(text)
    assert sorted(text[a:b] for a, b in runs) == sorted(digits)
    assert all(any(x <= a and b <= y for x, y in whole) for a, b in runs)


@pytest.mark.parametrize("lang, number, spelled", [
    ("en", "555-1234", "five five five one two three four"), ("de", "0151", "null eins fünf eins"), ("es", "612345678", "seis uno dos tres cuatro cinco seis siete ocho"),
    ("it", "0123", "zero uno due tre"), ("nl", "0123", "nul een twee drie"), ("pl", "0123", "zero jeden dwa trzy"), ("tr", "0532", "sıfır beş üç iki"),
    ("vi", "0912", "không chín một hai"), ("sv", "0123", "noll ett två tre")])
def test_codes_are_spelled_out(lang, number, spelled):
    assert "".join(said(lang, number)) == "".join(said(lang, spelled))


def test_codes_in_korean_and_mandarin():
    assert word("ko", "010-1234-5678", 0) == word("ko", "공일공", 0)
    assert word("zh", "电话是13812345678", -1) == "".join(said("zh", "一三八一二三四五六七八"))


def test_a_zero_may_be_said_like_the_letter():
    r = get_g2p("en")("0151")
    assert all(any(a[0] == "" for a in p.alts) for p in r.phones[:3]) and r.phones[3].ipa == "oʊ"


@pytest.mark.parametrize("lang, text, k, other", [
    ("en", "In 2020 $5 million was raised", 1, "twenty twenty"), ("en", "It cost $1,000.00", 2, "one thousand dollars"),
    ("en", "It cost $1,234.50", 2, "one thousand two hundred and thirty-four dollars and fifty cents"), ("en", "the 1990's", 1, "1990s"),
    ("es", "En 2020 $5 millones", 1, "2020"), ("pt", "Custa R$ 1.000,00", 1, "mil reais"), ("id", "harga $1.000,00", 1, "seribu dolar"),
    ("pl", "W 2020 $5 milionów", 1, "2020")])
def test_money_and_decades(lang, text, k, other):
    assert word(lang, text, k) == "".join(said(lang, other))


def test_a_grouped_number_is_not_a_year():
    assert word("en", "1,234 people", 0) == "".join(said("en", "one thousand two hundred and thirty-four"))
    assert word("en", "in 1234", 1) == "".join(said("en", "twelve thirty-four"))
    assert word("de", "1.234 Menschen", 0) == "".join(said("de", "eintausendzweihundertvierunddreißig"))


@pytest.mark.parametrize("lang", ["ar", "hi", "th", "ms", "sw", "nl", "en", "es"])
def test_money_written_the_other_way(lang):
    assert said(lang, "€1.234.567,89") and said(lang, "€1,234,567.89")


@pytest.mark.parametrize("text, k", [("This is my book. I like it.", 4), ("The part I like", 2), ("I book a flight", 0), ("the war I fought", 2),
                                     ("Great class! I learned a lot", 2), ("the type I like", 2), ("next level, I think", 2)])
def test_the_pronoun_i(text, k):
    assert word("en", text, k) == "aɪ"


@pytest.mark.parametrize("text, k", [("World War I was long", 2), ("Part I of the book", 1), ("Read Chapter I.", 2), ("Act I, scene two", 1), ("In World War I.", 3)])
def test_the_number_i(text, k):
    assert word("en", text, k) == word("en", "one", 0)


def test_type_i_may_be_either():
    r = get_g2p("en")("Type I diabetes")
    assert r.phones[slice(*r.words[1].phones)][0].alts


def test_i_in_other_languages():
    assert word("it", "I secoli passati", 0) == "i" and word("it", "il I secolo", 1) == "primo"
    assert word("pl", "I wojna i pokój", 0) == "i" and word("pl", "I wojna światowa", 0) != "i"
    assert word("ca", "És un segle. I ara?", 3) == "i"


def tones(text):
    return " ".join(f"{s.text}{s.tone}" for s in get_g2p("zh")(text).syllables)


@pytest.mark.parametrize("text, want", [
    ("两只猫", "只1"), ("那只鸟", "只1"), ("只有他", "只2"), ("他那只是说说", "只3"), ("我要还书", "还2 书1"), ("种子", "种3 子5"), ("种花", "种4"),
    ("这种花", "种3"), ("重写一遍", "重2"), ("体重来说", "重4"), ("数一数", "数3"), ("从一数到十", "数3"), ("人数到了", "数4"), ("太干", "干1"),
    ("饼干", "干1"), ("能干", "干4"), ("第三行", "行2"), ("弹吉他", "弹2"), ("子弹", "弹4"), ("中彩票", "中4"), ("中国", "中1"), ("教得好", "教1"),
    ("教室", "教4"), ("不得不去", "得2"), ("故事", "事5"), ("官司", "司5"), ("兩隻貓", "隻1"), ("還錢", "還2")])
def test_mandarin_characters_with_two_readings(text, want):
    assert all(x in tones(text) for x in want.split())


def test_mandarin_give_back_and_still():
    assert word("zh", "还钱", 0).startswith("xwan") and word("zh", "他还在", 1) == "xaɪ"
    assert said("zh", "我还没还")[-1].startswith("xwan") and word("zh", "这一行字", 1).endswith("ŋ")


def test_japanese_readings_in_context():
    for text in ("日本人です", "日本では"):                     # nihon and nippon
        p = get_g2p("ja")(text).phones[2]
        assert {"h", "pp"} <= {p.ipa, *(a[0] for a in p.alts)}
    assert word("ja", "あの方はどなたですか", 1) == "kata" and word("ja", "この方がいいです", 1) == "hoː"
    assert word("ja", "道が空いている", 2) == "sui" and word("ja", "席が空いている", 2) == "ai"
    assert word("ja", "帽子を被る", 2) == "kaburu" and word("ja", "損害を被った", 2).startswith("koː")
    assert word("ja", "毎日が辛くて泣いた", 2).startswith("ts") and word("ja", "このカレーは辛くて", 3).startswith("ka")


def test_french():
    assert word("fr", "Il est petit. Elle est là.", 2) == "pəti" and word("fr", "un petit enfant", 1) == "pətit"
    assert word("fr", "Bon anniversaire", 0).endswith("n") and word("fr", "Les yeux", 0).endswith("z")
    assert word("fr", "deux éditions", 1).endswith("sjɔ̃")
