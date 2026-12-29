"""Ways of writing that were read wrong, found by reading many texts the way people type them."""

import numpy as np
import pytest

from pronunciada.text import get_g2p, prepare_text


def read(text, lang):
    ref = get_g2p(lang)(prepare_text(text, lang))
    return [(w.text, "".join(p.ipa for p in ref.phones[slice(*w.phones)])) for w in ref.words]


def sounds(text, lang):
    return [s for _, s in read(text, lang)]


@pytest.mark.parametrize("lang, loud, plain", [
    ("en", "THE 18TH CENTURY", "the 18th century"), ("en", "IN THE 1980S", "in the 1980s"), ("en", "MAY 1ST", "may 1st"),
    ("ru", "В 1980-Х ГОДАХ", "в 1980-х годах"), ("fr", "LE 1ER JOUR", "le 1er jour"), ("fr", "LE 19E ET LE 2E", "le 19e et le 2e"),
    ("es", "EL 1ER DÍA", "el 1er día"), ("it", "LA CASA ERA BELLA", "la casa era bella"), ("it", "ERA", "era")])
def test_capitals_change_nothing(lang, loud, plain):
    assert sounds(loud, lang) == sounds(plain, lang)


def test_a_capital_right_after_a_number_is_no_ending():
    assert [w for w, _ in read("3D 5S 2A", "en")] == ["3", "D", "5", "S", "2", "A"]
    assert [w for w, _ in read("la 2A", "es")] == ["la", "2", "A"]


def test_two_capitals_before_a_number_are_letters():
    assert sounds("CO2 and MI6", "en")[::3] == ["sioʊ", "ɛmaɪ"]
    assert sounds("my 2 cats", "en")[0] == "maɪ"


@pytest.mark.parametrize("lang", ["cs", "sk", "pl"])
def test_an_initial_is_no_preposition(lang):
    said = sounds("George W. Bush w domu", lang)
    assert len(said[1]) > 1 and said[3] == "v"


@pytest.mark.parametrize("space", ["\u00a0", "\u202f", "\u2009", "\u2007"])
@pytest.mark.parametrize("lang", ["sk", "pl", "sv", "uk", "he", "hu", "fr", "ru"])
def test_any_thin_space_joins_a_number(lang, space):
    assert len(read(f"24{space}000", lang)) == 1 and sounds(f"24{space}000", lang) == sounds("24000", lang)


def test_a_dash_or_a_bullet_does_not_change_a_japanese_word():
    pytest.importorskip("pyopenjtalk")
    for before in ("– ", "- ", "—", "— ", "―", "― ", "・", "• ", "※"):
        assert sounds(before + "人の心", "ja") == sounds("人の心", "ja"), before
    assert read("人の心 – 人の体", "ja")[3] == ("人", "hito")
    assert sounds("-5度です", "ja")[0].startswith("mainasu") and len(read("3-5人", "ja")) == len(read("3–5人", "ja"))


@pytest.mark.parametrize("lang", ["en", "ru", "es", "de", "sv", "zh"])
def test_a_very_long_number_is_read(lang):
    assert read("1234567890" * 6, lang)


@pytest.mark.parametrize("lang", ["th", "ja", "zh", "en"])
def test_a_run_of_letters_that_is_no_word_is_refused_at_once(lang):
    with pytest.raises(ValueError, match="too long to be a word"):
        prepare_text("abcdefgh" * 30, lang)
    if lang == "th":
        assert prepare_text("ก" * 300, lang)


@pytest.mark.parametrize("nothing", [float("nan"), np.float64("nan")])
def test_an_empty_cell_of_a_table_is_no_word(nothing):
    with pytest.raises(ValueError, match="empty"):
        prepare_text(nothing, "en")
