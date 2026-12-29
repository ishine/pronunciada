"""The same words written another way are read the same: capitals, quotation marks, special spaces and hyphens, dates."""
import pytest

from pronunciada.text import get_g2p, prepare_text


def read(lang, text):
    ref = get_g2p(lang)(prepare_text(text, lang))
    return [(w.text, "".join(p.ipa for p in ref.phones[slice(*w.phones)])) for w in ref.words]


def sounds(lang, text):
    return [s for _, s in read(lang, text)]


@pytest.mark.parametrize("lang,text", [
    ("it", "il gatto dorme"), ("it", "le truppe"), ("de", "ich heiße Anna"), ("de", "die große Frage"), ("fr", "il n'y a pas de pain"),
    ("es", "mi perro duerme"), ("pt", "o gato dorme aqui"), ("en", "the cat sleeps here"), ("ru", "собака спит дома")])
def test_a_sentence_in_capitals(lang, text):
    assert sounds(lang, text.upper()) == sounds(lang, text)


def test_short_forms_in_capitals_are_still_letters():
    assert sounds("de", "UND DIE CDU FEHLT")[2] == sounds("de", "die CDU")[1]
    assert sounds("en", "the US and us") == [*sounds("en", "the"), "juɛs", *sounds("en", "and us")]
    assert sounds("en", "a Ph.D. student")[1] == sounds("en", "P.H.D.")[0]


@pytest.mark.parametrize("lang,word", [("ru", "что"), ("de", "unpopuläre"), ("it", "dal"), ("en", "stop"), ("fr", "maison")])
@pytest.mark.parametrize("marks", ["'{}'", "‘{}’", "‚{}‘", "`{}`"])
def test_a_word_in_single_quotes(lang, word, marks):
    assert sounds(lang, marks.format(word)) == sounds(lang, word)


def test_an_apostrophe_that_belongs_to_the_word_stays():
    assert [w for w, _ in read("en", "the boys' room, goin' home")][1::2] == ["boys'", "goin'"]
    assert sounds("en", "rock 'n' roll")[1] == "ɛn"
    assert [w for w, _ in read("en", "the ‘big dog’ ran")] == ["the", "big", "dog", "ran"]


def test_french_est_after_an_apostrophe():
    assert sounds("fr", "C'EST BIEN") == sounds("fr", "c'est bien")
    for text in ("il s'est levé", "qu'est-ce que"):
        ref = get_g2p("fr")(prepare_text(text, "fr"))
        st = [p for p in ref.phones if p.ipa in "st"]
        assert any(p.alts for p in st), text
    assert sounds("fr", "le couvent")[1] == "kuvɑ̃"


def test_a_capital_letter_at_the_start_of_a_sentence():
    assert sounds("pl", "To jest dom. W domu jest pies.")[3] == "v"
    for text in ("- Tieto deti", "❤ Tieto deti", "'Tieto deti"):
        assert sounds("sk", text) == sounds("sk", "Tieto deti")


def test_chinese_adverbs():
    for text, k in (("轻轻地", 0), ("他高兴地笑了", 2), ("悄悄地走", 0)):
        assert sounds("zh", text)[k].endswith("tɤ")
    for text in ("这个地方", "目的地", "土地问题", "天地"):
        assert "ti" in "".join(sounds("zh", text))


def test_special_spaces_and_hyphens():
    assert sounds("fi", "Tulen 7.\u00a0joulukuuta.") == sounds("fi", "Tulen 7. joulukuuta.")
    assert sounds("it", "Giovanni Paolo\u00a0II") == sounds("it", "Giovanni Paolo II")
    assert sounds("fr", "10\u202f000 personnes") == sounds("fr", "10000 personnes")
    assert sounds("hu", "7\u2011én") == sounds("hu", "7-én")
    assert sounds("sk", "Idem spať ❤\ufe0f") == sounds("sk", "Idem spať")


@pytest.mark.parametrize("lang,spoken", [("it", "15 maggio 2024"), ("fr", "15 mai 2024"), ("es", "15 de mayo de 2024"), ("pt", "15 de maio de 2024"),
                                         ("ru", "15 мая 2024 года"), ("en", "15 may 2024")])
def test_a_date_in_figures(lang, spoken):
    assert "".join(sounds(lang, "15.05.2024")) == "".join(sounds(lang, spoken))
    assert [w for w, _ in read(lang, "15.05.2024")] == ["15", "05", "2024"]


def test_a_danish_letter():
    assert sounds("da", "vitamin A")[1] == sounds("da", "A4")[0]
