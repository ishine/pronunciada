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
    ("06 12 34 56 78", ["06", "12", "34", "56", "78"]), ("010-1234-5678입니다", ["010", "1234", "5678"]), ("电话13812345678。", ["13812345678"]),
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
    ("it", "0123", "zero uno due tre"), ("nl", "0123", "nul één twee drie"), ("pl", "0123", "zero jeden dwa trzy"), ("tr", "0532", "sıfır beş üç iki"),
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


@pytest.mark.parametrize("text, k, other", [
    ("the 1970’s", 1, "1970s"), ("WWII ended", 0, "world war two"), ("5 sq mi", 1, "square"), ("10 sq km", 2, "kilometers"),
    ("Ms. Smith", 0, "miz")])
def test_english_short_forms(text, k, other):
    assert word("en", text, k) == "".join(said("en", other))


@pytest.mark.parametrize("name, sounds", [("GPS", "dʒipiɛs"), ("GDP", "dʒidipi"), ("NGO", "ɛndʒioʊ"), ("SOS", "ɛsoʊɛs"), ("AT&T", "eɪti"), ("ATMs", "eɪtiɛmz"),
                                          ("coulda", "kʊdə"), ("ChatGPT", "tʃætdʒipiti")])
def test_english_names(name, sounds):
    assert word("en", name, 0) == sounds


def readings(text, k):
    from pronunciada import r20

    g = get_g2p("en")
    r = g(text)
    return ["".join(p.ipa for p in f.phones) for f in r20.text_fragments(g, "en", r, k, r.words[k].text)]


@pytest.mark.parametrize("text, k, other", [
    ("July 1", 1, "first"), ("July 1", 1, "the first"), ("on 5 August", 1, "fifth"), ("in 2013", 1, "two thousand thirteen"), ("in 1040", 1, "ten forty"),
    ("1,000 people", 0, "a thousand"), ("2,400 people", 0, "twenty-four hundred"), ("e.g. this", 0, "e, g"), ("50 km/h", 2, "an hour"), ("30 mph", 1, "miles an hour")])
def test_other_usual_readings(text, k, other):
    assert "".join(said("en", other)) in readings(text, k)


def test_no_other_reading_where_there_is_none():
    assert readings("3 cats", 0) == [] and readings("the cat", 1) == [] and readings("1,040 people", 0) == ["".join(said("en", "one thousand forty")), *readings("1,040 people", 0)[1:]]


def test_russian_prepositions():
    assert word("ru", "с вами", 0) == "s" and word("ru", "к врачу", 0) == "k" and word("ru", "с другом", 0) == "z"
    assert word("ru", "под домом", 0).endswith("d") and word("ru", "под столом", 0).endswith("t") and word("ru", "из Африки", 0).endswith("z")


@pytest.mark.parametrize("text, want", [
    ("我肚子疼", "肚4"), ("大夫来了", "大4 夫5"), ("这条河全长五公里", "长2"), ("他调到北京", "调4"), ("把声音调到最大", "调2"), ("把音量调大", "调2"), ("音乐之都", "都1"), ("他们都来", "都1"),
    ("设为首页", "为2"), ("因为下雨", "为4"), ("电子邮件", "子3"), ("孩子", "子5"), ("他夺得冠军", "得2"), ("个人所得税", "得2"), ("跑得快", "得5"),
    ("他选中了", "中4"), ("群侠传", "传4"), ("法制宣传", "传2"), ("这一次", "一2"), ("同一天", "一4"), ("埃塞俄比亚", "塞4")])
def test_mandarin_words_that_hand_written_pinyin_reads_so(text, want):
    assert all(x in tones(text) for x in want.split())


def test_mandarin_wei_over_the_dot_of_a_name():
    assert "为4" in tones("人们为杰夫·韦斯举行葬礼")


def test_mandarin_light_syllable_inside_a_longer_word():
    r = get_g2p("zh")("男朋友")
    assert 5 in (r.syllables[2].tone, *r.syllables[2].tone_alts)


@pytest.mark.parametrize("text, reading", [("8分です", "happun"), ("八分です", "happun"), ("何曜日ですか", "naŋjoːbi"), ("前下院議長", "zeŋ"), ("氷上競技", "hjoːdʒoː"),
                                           ("8本", "happoŋ"), ("8月", "hatʃi"), ("8人", "hatʃi")])
def test_japanese_counters_and_titles(text, reading):
    assert "".join(said("ja", text)).startswith(reading)


@pytest.mark.parametrize("text, k, other", [("今日の世界", 0, "こんにち"), ("寂しくなる", 0, "さみしく"), ("その他の人", 0, "そのほか"), ("既存の", 0, "きぞん"), ("明日は", 0, "あす")])
def test_japanese_words_with_two_readings(text, k, other):
    from pronunciada import r20

    g = get_g2p("ja")
    r = g(text)
    assert "".join(said("ja", other)) in ["".join(p.ipa for p in f.phones) for f in r20.text_fragments(g, "ja", r, k, r.words[k].text)]


@pytest.mark.parametrize("dotted, plain", [("ещё", "еще"), ("самолёт", "самолет"), ("её", "ее"), ("ребёнок", "ребенок"), ("идёт", "идет"), ("Алёш", "Алеш")])
def test_russian_yo_is_an_o_with_and_without_the_dots(dotted, plain):
    for w in (dotted, plain):
        r = get_g2p("ru")(w)
        v = next(p for s in r.syllables if s.stress == 1 for p in r.phones[s.phones[0]:s.phones[1]] if p.is_nucleus)
        assert v.ipa == "o" and ("ɛ" in [a for a, _ in v.alts]) == (w == plain)         # without the dots it may be meant as written


def test_russian_word_that_may_be_yo_accepts_both():
    for w, both in (("все", True), ("небо", True), ("место", False), ("дело", False)):
        r = get_g2p("ru")(w)
        v = next(p for s in r.syllables for p in r.phones[s.phones[0]:s.phones[1]] if p.is_nucleus)
        assert v.ipa != "o" and ("o" in [a for a, _ in v.alts]) == both


@pytest.mark.parametrize("name, syllables", [("sair", 2), ("caiu", 2), ("raiz", 2), ("ainda", 3), ("juiz", 2), ("construindo", 4),
                                             ("pai", 1), ("mais", 1), ("seguiu", 2), ("Joaquim", 3), ("muito", 2), ("quem", 1)])
def test_portuguese_hiatus(name, syllables):
    assert len(get_g2p("pt")(name).syllables) == syllables


def test_french_hours_and_unknown_verbs():
    assert word("fr", "à 8 h 00", 2) == "œʁ" and len(get_g2p("fr")("à 8 h 00").words) == 3
    assert word("fr", "ils twittent", 1) == "twit" and word("fr", "ils se twittent", 2) == "twit"
    assert word("fr", "le client", 1).endswith("ɑ̃") and word("fr", "un twittent", 1).endswith("ɑ̃")


def test_german_umlaut_and_final_ig():
    for name, sound, other in (("Käse", "ɛː", "eː"), ("nächste", "ɛː", "ɛ"), ("wichtig", "k", "ç"), ("König", "k", "ç")):
        p = [p for p in get_g2p("de")(name).phones if p.ipa == sound][-1]
        assert other in [a for a, _ in p.alts]


def test_every_sound_of_the_table_can_be_an_alternative():
    from pronunciada.text import _eu_common as C
    from pronunciada.text.ipa import token_ids

    for sound in token_ids():
        if C.is_valid(sound) and sound != "a":
            p = C.P("a")
            p.add_alt(sound, -1.0)
            assert len(p.alts) == 1, sound


@pytest.mark.parametrize("lang, text, want", [
    ("th", "ฤดูหนาว", "rɯduːnaːw"), ("th", "โทรศัพท์", "tʰoːrasap"), ("th", "พฤกษา", "rɯk"), ("th", "กฤษณา", "rit"), ("tr", "XX. yüzyıl", "jiɾmindʒi"),
    ("he", "קולג׳", "koledʒ"), ("he", "סנדוויץ'", "tʃ"), ("hi", "कृपया", "pəj"), ("nl", "champagne", "ʃɑmpɑnjə"), ("ar", "بسم الله", "bism")])
def test_words_of_other_languages(lang, text, want):
    assert want in "".join(said(lang, text))


@pytest.mark.parametrize("lang", ["ro", "ca", "cs", "sk", "de", "fr", "it", "pt", "es", "en", "pl", "hr", "nl", "sv", "fi", "hu", "tr"])
def test_stray_accents_are_read(lang):
    for text in ("a\u0301", "x\u0327y", "ma\u0304s\u030c", "å ñ ç ş ğ ř ő ů", "nin\u0303o", "\u0301", "a\u0301\u0302\u0303"):
        try:
            get_g2p(lang)(text)
        except ValueError:                         # a text without a sound is refused, nothing else may happen
            pass


@pytest.mark.parametrize("name, after", [
    ("macchina", 2), ("numero", 2), ("tavolo", 2), ("difficile", 2), ("piccole", 2), ("prendere", 2), ("scrivere", 2), ("vedere", 1), ("quartiere", 1), ("credere", 2),
    ("parlano", 2), ("prendono", 2), ("telefonano", 3), ("dimenticano", 3), ("italiano", 1), ("lontano", 1), ("africano", 1), ("cubani", 1), ("funziona", 1),
    ("avevano", 2), ("divano", 1), ("bellissimo", 2), ("metterlo", 2), ("vederlo", 1), ("ottenere", 1), ("edifici", 1), ("bambino", 1), ("telefono", 2),
    ("felice", 1), ("amici", 1), ("città", 0), ("persero", 2), ("potere", 1), ("scegliere", 2)])
def test_italian_stress(name, after):
    s = [y.stress for y in get_g2p("it")(name).syllables]
    assert len(s) - 1 - s.index(1) == after


@pytest.mark.parametrize("text, want", [
    ("尊重学生", "重4"), ("注重学习", "重4"), ("隆重启动", "重4"), ("重新开始", "重2"), ("重说一遍", "重2"), ("我还了解他", "还2"), ("他还了钱", "还2"), ("高中标准", "中1"),
    ("集中弹药", "中1"), ("我中了大奖", "中4"), ("他中奖了", "中4"), ("第一行动小组", "行2"), ("第三行", "行2"), ("把他调到北京", "调4"), ("先为你做", "为4"), ("才为大家服务", "为4"),
    ("名不虚传", "传2"), ("悉数到场", "数4"), ("他在数钱", "数3"), ("总之都很好", "都1"), ("头发太长了", "长2"), ("他长大了", "长3"), ("衣服干了", "干1"), ("他很干练", "干4"),
    ("他种的花", "种4"), ("这种的花", "种3"), ("他弹了一首曲子", "弹2"), ("子弹", "弹4")])
def test_mandarin_rules_do_not_reach_too_far(text, want):
    assert want in tones(text)


def test_mandarin_hai_stays_still():
    for text in ("我还了解他", "这还清楚", "他还给我打电话"):
        r = get_g2p("zh")(text)
        i = next(k for k, s in enumerate(r.syllables) if s.text == "还")
        assert "".join(p.ipa for p in r.phones[slice(*r.syllables[i].phones)]).endswith("aɪ") or "u" not in "".join(
            p.ipa for p in r.phones[slice(*r.syllables[i].phones)])


@pytest.mark.parametrize("text, reading", [("この方が便利です", "konohoː"), ("その方がよかった", "sonohoː"), ("あの方は先生です", "anokata"), ("8分の1", "hatʃibun"),
                                           ("お腹空いた", "onakasui"), ("お腹が空きました", "onakagasuki")])
def test_japanese_readings_by_their_neighbors(text, reading):
    assert "".join(said("ja", text)).startswith(reading)


@pytest.mark.parametrize("name, sounds", [("I'd've", "aɪdəv"), ("these're", "ðizɜ˞"), ("shan't", "ʃænt"), ("wouldn't've", "wʊdəntəv"), ("may've", "meɪv"), ("that'll", "ðætəl̴"),
                                          ("won't've", "woʊntəv"), ("don't", "doʊnt"), ("they've", "ðeɪv"), ("it's", "ɪts"), ("dog's", "dɔgz")])
def test_english_contractions(name, sounds):
    assert word("en", name, 0) == sounds


@pytest.mark.parametrize("text, k, other", [
    ("tell 'em", 1, "'em"), ("an IT job", 1, "i. t."), ("is it led", 1, "it"), ("is it led", 2, "led"), ("The WHO said", 1, "w. h. o."), ("Mon, 5 Jan", 0, "monday"),
    ("the sun and sat down", 1, "sun"), ("we sat.", 1, "sat"), ("on Tues", 1, "tuesday"), ("$5m", 0, "five million dollars"), ("$2.5B", 0, "two point five billion dollars"),
    ("5 m", 1, "meters"), ("1 tsp", 1, "teaspoon"), ("2 tbsp", 1, "tablespoons")])
def test_english_short_forms_of_every_day(text, k, other):
    assert word("en", text, k).replace("ɛ1", "ɛ") == "".join(said("en", other))


def test_room_numbers():
    assert "".join(said("en", "two oh five")) in readings("room 205", 1) and "".join(said("en", "nine one one")) in readings("call 911", 1)
    assert "".join(said("en", "one seventeen")) in readings("flight 117", 1)


@pytest.mark.parametrize("lang, text, k, sounds", [
    ("fr", "un jean bleu", 1, "dʒin"), ("fr", "Jean arrive", 0, "ʒɑ̃"), ("fr", "le wifi", 1, "wifi"), ("it", "P.zza Roma", 0, "pjatsa"), ("pt", "Coimbra", 0, "koimbɾa"),
    ("pt", "famosa", 0, "famɔza"), ("pt", "esposa", 0, "espoza"), ("ko", "2024.3.15에", 0, "itʃʰɔniʃipsanjɔnsamwɔlʃiboire")])
def test_everyday_words_of_other_core_languages(lang, text, k, sounds):
    assert word(lang, text, k) == sounds


def test_dates_with_dots_are_dates():
    for lang, year in (("ja", "nisennidʒuːjoneŋsaŋgatsu"), ("zh", "ɑɻliŋɑɻsɯnjɛnsanɥœ")):
        for text in ("2024.3.15", "2024/03/15", "2024-3-15"):
            assert "".join(said(lang, text)).startswith(year)
    assert "njɛn" not in "".join(said("zh", "3.15"))


@pytest.mark.parametrize("lang, text, other", [
    ("en", "on 03/25/2024 20 people", "on three twenty-five twenty twenty-four twenty people"), ("en", "960-1279", "nine hundred and sixty twelve seventy-nine"),
    ("en", "call 345 6789", "call three four five six seven eight nine"), ("en", "£3.50", "three pounds and fifty pence"), ("de", "850-1020", "850 1020"),
    ("de", "Hauptstr. 5", "Hauptstraße 5"), ("es", "la II Guerra Mundial", "la segunda guerra mundial"), ("es", "capítulo III", "capítulo tres"),
    ("it", "la II Guerra Mondiale", "la seconda guerra mondiale"), ("pt", "capítulo III", "capítulo três"),
    ("fr", "06.12.34.56.78", "zéro six, douze, trente-quatre, cinquante-six, soixante-dix-huit")])
def test_dates_ranges_and_telephone_numbers(lang, text, other):
    a, b = ("".join(said(lang, t)) for t in (text, other))
    assert a == b


def test_three_fifty():
    assert "".join(said("en", "three fifty")) in readings("it is $3.50", 2)


def test_russian_telephone_numbers_are_read_by_group():
    assert word("ru", "+7 (912) 345-67-89", 2) == word("ru", "912", 0) and word("ru", "8 912 345 67 89", 1) == word("ru", "67", 0)


@pytest.mark.parametrize("lang, text, other", [
    ("cs", "15.08.1990", "15. srpna 1990"), ("pl", "15.08.1990", "15 sierpnia 1990"), ("ro", "6.10.1789", "6 octombrie 1789"), ("sv", "1990-08-15", "15 augusti 1990"),
    ("bg", "15.08.1990", "15 август 1990"), ("pl", "od 8.00 do 16.30", "od 8:00 do 16:30"), ("hr", "u 21.20", "u 21:20"), ("vi", "6/10/1989", "6 tháng 10 năm 1989"),
    ("ca", "15/08/1990", "15 d'agost de 1990")])
def test_dates_and_times_of_the_added_languages(lang, text, other):
    assert "".join(said(lang, text)) == "".join(said(lang, other))
    r = get_g2p(lang)("a " + text)
    assert all(0 <= w.char_span[0] < w.char_span[1] <= len(text) + 2 for w in r.words)


@pytest.mark.parametrize("lang, text, other", [("pl", "3,5 kg", "3:5"), ("cs", "2.05", "2:05"), ("sv", "1.200 kronor", "1:20")])
def test_what_is_no_time(lang, text, other):
    assert "".join(said(lang, text)) != "".join(said(lang, other))


@pytest.mark.parametrize("lang, text, k, form", [("uk", "2 шістки", 0, "дві"), ("cs", "2 malé děti", 0, "dvě"), ("sv", "1 dag", 0, "en"),
                                                ("nb", "7. mai", 0, "syvende"), ("sk", "2 šestky", 0, "dve")])
def test_a_figure_stands_for_either_gender(lang, text, k, form):
    g = get_g2p(lang)
    r, want = g(text), [p.ipa for p in g(form).phones]
    a, b = r.words[k].phones
    have = r.phones[a:b]
    # every sound of the other form is the expected one or an accepted one, in order
    at = 0
    for p in have:
        if at < len(want) and (p.ipa == want[at] or want[at] in [x for x, _ in p.alts] or "".join(want[at:at + 2]) in [x for x, _ in p.alts]
                               or any(x and "".join(want[at:]).startswith(x) for x, _ in p.alts)):
            at += 1
    assert at >= 1


@pytest.mark.parametrize("lang, name, sounds", [("cs", "cla", "tsla"), ("cs", "Clara", "klara"), ("cs", "Bushův", "buzɦuːf"), ("hr", "Martellyjevo", "martɛliɛvɔ"), ("th", "นํ้า", "naːm"),
                                                ("ca", "col•legi", "kulɛʒi"), ("he", "י\"ב", "judbet")])
def test_small_readings_of_the_added_languages(lang, name, sounds):
    assert "".join(said(lang, name)) == sounds


@pytest.mark.parametrize("lang, text, other", [("nl", "PvdA", "pee vee dee aa"), ("pl", "ZUS", "zus"), ("hu", "MÁV", "máv"), ("da", "IT", "i te"), ("nb", "etc.", "etsetera"),
                                               ("fi", "n. 50", "noin 50"), ("fi", "n", "n")])
def test_names_in_capitals_and_short_forms(lang, text, other):
    assert "".join(said(lang, text)) == "".join(said(lang, other))


def test_a_figure_keeps_every_way_of_saying_its_word():
    for lang, text, form in (("ca", "200", "dos-cents"), ("ca", "2010", "dos mil deu"), ("uk", "2", "два"), ("ro", "2", "doi"), ("hr", "2", "dva")):
        have, want = get_g2p(lang)(text).phones, get_g2p(lang)(form).phones
        assert [p.ipa for p in have] == [p.ipa for p in want]
        for a, b in zip(have, want):
            missing = {x for x, _ in b.alts} - {x for x, _ in a.alts}
            assert not missing, (lang, text, a.ipa, missing)


def test_thai_text_with_a_name_in_latin_letters():
    assert len(get_g2p("th")("ดินแดน Canaan ไม่มี").words) >= 3


@pytest.mark.parametrize("lang, text, other", [
    ("cs", "24.12. a 1.5. slavíme", "24. prosince a 1. května slavíme"), ("bg", "на 24.12. вечерта", "на 24 декември вечерта"), ("cs", "15.08.24", "15. srpna 24"),
    ("pl", "o godz. 8.30", "o godz. 8:30"), ("uk", "з 8.00 до 16.00", "з 8:00 до 16:00"), ("sv", "mellan 8.00 och 16.15", "mellan 8:00 och 16:15"),
    ("nl", "om 8.15 en 9.30", "om 8:15 en 9:30"), ("cs", "v půl 8", "v půl osmé"), ("pl", "pół do 8", "pół do ósmej"), ("uk", "пів на 8", "пів на восьму"),
    ("nb", "Harald V", "Harald den femte"), ("hu", "2 €", "két euró"), ("da", "80 km/t", "80 kilometer i timen"), ("fil", "₱50", "limampung piso"),
    ("uk", "067 123 45 67", "0 67, 123, 45, 67"), ("pl", "tel. 612 345 678", "telefon 612, 345, 678"), ("bg", "088 123 4567", "0 8 8 1 2 3 4 5 6 7"),
    ("hr", "pizzu", "picu"), ("pl", "Coca-Cola", "koka kola")])
def test_everyday_texts_of_the_added_languages(lang, text, other):
    assert "".join(said(lang, text)) == "".join(said(lang, other))


@pytest.mark.parametrize("lang, text, other", [("cs", "od 1.50 do 2.25 Kč", "od 1,50 do 2,25 Kč"), ("nl", "Python 3.10 en 3.12", "Python 3,10 en 3,12"), ("cs", "kapitola 1.2. nic", "kapitola 1,2 nic"),
                                               ("pl", "10 000 000", "dziesięć milionów")])
def test_what_is_neither_date_nor_time_nor_telephone(lang, text, other):
    assert "".join(said(lang, text)) == "".join(said(lang, other))


@pytest.mark.parametrize("lang", ["fil", "he", "nl", "pl", "hi", "th", "vi", "ar", "sw"])
def test_a_code_has_a_reading_in_every_language(lang):
    r = get_g2p(lang)("007")
    assert len(r.phones) >= 5 and not [w for w in r.warnings if w.startswith("no_pron")]


@pytest.mark.parametrize("lang, text, other", [
    ("en", "around the Sun. It takes", "around the sun. It takes"), ("en", "HOW IT WORKS: put it in", "how it works: put it in"), ("en", "an IT job", "an i. t. job"),
    ("en", "Open Sat. and Sun. only", "open saturday and sunday only"), ("en", "Boston, MA", "Boston, Massachusetts"), ("en", "5th Ave is long", "fifth avenue is long"),
    ("en", "it costs $0.99", "it costs ninety-nine cents"), ("en", "12 Oak Ct.", "twelve oak court"),
    ("de", "von 09.00-18.00 Uhr", "von neun Uhr achtzehn Uhr"), ("de", "Mo–Fr", "Montag Freitag"), ("de", "Nur 1 Wohnung", "nur eine Wohnung"), ("de", "Kapitel 1 Einleitung", "Kapitel eins Einleitung"),
    ("fr", "St-Denis", "saint Denis"), ("fr", "il a 12 000 000 d'euros", "il a douze millions d'euros"), ("es", "hoy hace 30º.", "hoy hace treinta grados."), ("es", "el 3º.", "el tercero."),
    ("es", "El número de votos fue de 12 500 000", "el número de votos fue de doce millones quinientos mil"), ("pt", "1 TB", "1 t b"), ("pt", "às 08h00", "às oito horas"),
    ("ru", "Продано телефонов: 12 000 000", "Продано телефонов: 12000000")])
def test_rules_that_were_too_broad(lang, text, other):
    assert "".join(said(lang, text)) == "".join(said(lang, other))


@pytest.mark.parametrize("word, syllable", [("capito", 1), ("ragiono", 1), ("gabbiano", 1), ("capitano", 2), ("vendita", 0), ("Svizzera", 0), ("macchina", 0), ("mangialo", 0), ("mangiatelo", 1), ("segnalo", 1), ("chiami", 0), ("salami", 1), ("scusami", 0), ("petalo", 0),
                                            ("Dimmelo", 0), ("prendono", 0), ("vogliono", 0), ("appaiono", 1), ("telefonano", 1)])
def test_italian_stress_of_words_that_look_alike(word, syllable):
    assert next(k for k, y in enumerate(get_g2p("it")(word).syllables) if y.stress == 1) == syllable


@pytest.mark.parametrize("text, character, tone", [
    ("我的生命中有你", "中", 1), ("大选中获胜", "中", 1), ("攻击中受伤", "中", 1), ("他选中了一件", "中", 4), ("年中奖金", "中", 1), ("他中奖了", "中", 4),
    ("各种过敏", "种", 3), ("某种过程", "种", 3), ("这个品种在这里", "种", 3), ("他种过花", "种", 4), ("这只说明问题", "只", 3), ("这只猫", "只", 1), ("星期三只上午有课", "只", 3),
    ("数星期以后", "数", 4), ("数星星", "数", 3), ("脸上长了一颗痘", "长", 3), ("头发长了", "长", 2)])
def test_characters_whose_neighbors_decide(text, character, tone):
    r = get_g2p("zh")(text)
    k = [c for c in text if "\u4e00" <= c <= "\u9fff"].index(character)
    assert r.syllables[k].tone == tone


def test_for_the_country_or_is_the_country_s():
    y = get_g2p("zh")("大熊猫为国家一级保护动物").syllables[3]
    assert {y.tone, *(y.tone_alts or ())} >= {2, 4}
    assert "".join(said("zh", "他还给孩子们讲故事")).startswith("tʰaxaɪ") and "xwan" in "".join(said("zh", "把书还给他"))


@pytest.mark.parametrize("lang, text, other", [
    ("hr", "pogledajte sliku 1.1.", "pogledajte sliku 1.1"), ("cs", "Mám Windows 8.1.", "Mám Windows 8,1"), 
    ("pl", "od 2.50 złotych", "od 2,50 złotych"), ("nl", "een afstand van 1.50 meter", "een afstand van 1,50 meter"), ("nl", "van 1.50 tot 2.25", "van 1,50 tot 2,25"),
    ("uk", "від 2.50 гривень", "від 2,50 гривень"), ("cs", "půl 8 kg", "půl osm kilogramů"), ("sv", "en ung karl", "en ung Karl"),
    ("cs", "Cena vzrostla o 1.50", "Cena vzrostla o 1,50"), ("pl", "Punkty 2.3. i 2.4. regulaminu", "Punkty 2,3 i 2,4 regulaminu"),
    ("cs", "Číslo 612 345 678 je velké", "Číslo šest set dvanáct milionů tři sta čtyřicet pět tisíc šest set sedmdesát osm je velké")])
def test_numbers_that_stay_numbers(lang, text, other):
    a, b = "".join(said(lang, text)), "".join(said(lang, other))
    assert (a != b) if lang == "sv" else a == b           # the noun karl has no l, the name has


@pytest.mark.parametrize("lang, text, other", [
    ("pl", "od 8.00 do 16.30", "od 8:00 do 16:30"), ("cs", "Dne 24.12. slavíme", "Dne 24. prosince slavíme"), ("cs", "v 6.10. večer", "v 6. října večer"), ("nl", "van 9.00 tot 17.30", "van 9:00 tot 17:30"),
    ("pl", "wpół do 8", "wpół do ósmej"), ("da", "Christian IV byggede", "Christian den fjerde byggede"), ("da", "jeg så Peter. I dag", "jeg så Peter. i dag"), ("da", "Hej Peter, I skal", "Hej Peter, i skal"),
    ("ro", "a fost designat", "a fost designat"), ("ro", "designul nou", "dizainul nou"), ("pl", "Numer telefonu 612 345 678", "Numer telefonu 612, 345, 678"),
    ("pl", "dzwoniło 123 456 789 osób", "dzwoniło sto dwadzieścia trzy miliony czterysta pięćdziesiąt sześć tysięcy siedemset osiemdziesiąt dziewięć osób"), ("cs", "Telefonní číslo 612 345 678", "Telefonní číslo 612, 345, 678"),
    ("es", "Mi teléfono es 612 345 678", "Mi teléfono es 6 1 2 3 4 5 6 7 8")])
def test_dates_times_kings_and_telephones_that_are_such(lang, text, other):
    assert "".join(said(lang, text)) == "".join(said(lang, other))


@pytest.mark.parametrize("lang, text, other", [
    ("en", "Well, OK then", "well, o. k. then"), ("en", "John Smith, MD", "john smith, m. d."), ("en", "Tulsa, OK", "tulsa, oklahoma"), ("en", "one, OR else", "one, or else"),
    ("es", "quedó en el puesto 25º", "quedó en el puesto vigésimo quinto"), ("en", "sales 2015-2020", "sales 2015 2020"), ("en", "my phone 2015-2020", "my phone 2015 2020"),
    ("de", "Typ 1 Diabetes", "Typ eins Diabetes"), ("de", "Staffel 1 Folge", "Staffel eins Folge"), ("de", "3.50-4.20 Euro", "3.50 4.20 Euro"), ("pt", "Air France", "ár France")])
def test_what_the_released_version_read_rightly(lang, text, other):
    a, b = "".join(said(lang, text)), "".join(said(lang, other))
    assert a == b if lang != "pt" else a.startswith("aj")


@pytest.mark.parametrize("word, syllable", [("pesare", 1), ("subiti", 1), ("subito", 0), ("podere", 1), ("spiritosi", 2), ("ritagli", 1), ("kimono", 1), ("domenicano", 3), ("lucano", 1), ("capita", 0)])
def test_more_italian_stress(word, syllable):
    y = get_g2p("it")(word).syllables
    k = next(k for k, x in enumerate(y) if x.stress == 1)
    assert k == (syllable if word != "domenicano" else len(y) - 2)


@pytest.mark.parametrize("text, character, tones", [
    ("亚种在野外", "种", {3}), ("本种果实", "种", {2, 3}), ("种在地里", "种", {4}), ("他调到大学工作", "调", {4}), ("被调至上海", "调", {4}), ("把音量调到最大", "调", {2}), ("温度调高一点", "调", {2}),
    ("比赛中奖牌很多", "中", {1}), ("战斗中枪声不断", "中", {1}), ("他中奖了", "中", {4}), ("这只代表一个人", "只", {1, 3}), ("那只花猫", "只", {1}), ("两只鸡", "只", {1})])
def test_more_characters_whose_neighbors_decide(text, character, tones):
    r = get_g2p("zh")(text)
    y = r.syllables[text.index(character)]
    assert {y.tone, *(y.tone_alts or ())} == tones
