"""Contradictions in a result that testers found: silence that passed, grades of failed words, the tone that was accepted but not asked for."""
import copy

import numpy as np
import pytest

from pronunciada import Scorer


@pytest.fixture(scope="module")
def scorers():
    made = {}

    def get(lang):
        if lang not in made:
            made[lang] = Scorer(lang, threads=2)
        return made[lang]
    return get


@pytest.mark.parametrize("lang, text", [("de", "Mann"), ("de", "ja"), ("en", "a"), ("zh", "啊"), ("ja", "あ")])
@pytest.mark.parametrize("seconds", [1.5, 2, 3, 4])
def test_silence_never_passes(scorers, lang, text, seconds):
    for wav in (np.zeros(int(16000 * seconds), np.float32), np.full(int(16000 * seconds), 1e-6, np.float32)):
        r = scorers(lang).score(wav, text)
        assert r.prob < 0.01 and all(w.omitted for w in r.words)
        assert not any(w.found for w in scorers(lang).timings(wav, text).words)


def test_judge_is_asked_for_the_tone_that_was_heard():
    from pronunciada import judge as J
    from pronunciada.text import get_g2p

    ref = get_g2p("zh")("朋友很好")
    i = next(k for k, s in enumerate(ref.syllables) if s.tone_alts)
    alt = ref.syllables[i].tone_alts[0]
    heard = [{"tone_heard": alt if k == i else s.tone} for k, s in enumerate(ref.syllables)]
    other = J.as_heard(ref, heard)
    assert other.syllables[i].tone == alt and ref.syllables[i].tone != alt and len(other.phones) == len(ref.phones)
    assert J.as_heard(ref, [{"tone_heard": s.tone} for s in ref.syllables]) is None
    wrong = next(t for t in range(1, 5) if t != ref.syllables[i].tone and t not in ref.syllables[i].tone_alts)
    assert J.as_heard(ref, [{"tone_heard": wrong} for _ in ref.syllables[:i + 1]] + [{}] * (len(ref.syllables) - i - 1)) is None or \
        J.as_heard(ref, [{"tone_heard": wrong} for _ in ref.syllables]).syllables[i].tone != wrong
    a = {"word": np.zeros(len(ref.words)), "sound": np.zeros(len(ref.phones)), "tone": np.zeros(len(ref.phones))}
    b = {k: v + 1 for k, v in copy.deepcopy(a).items()}
    J.better(a, b, ref, other)
    k = ref.syllables[i].word
    assert a["word"][k] == 1 and a["word"].sum() == 1 and a["sound"].sum() == ref.words[k].phones[1] - ref.words[k].phones[0]
    J.better(a, {k: v - 5 for k, v in b.items()}, ref, other)
    assert a["word"][k] == 1                                    # only a likelier reading is taken


TEXT = "The quick brown fox jumps over the lazy dog"


@pytest.mark.parametrize("text, missing", [("The quick wonderful brown fox jumps over the lazy dog", ["wonderful"]),
                                           ("The quick brown fox jumps carefully over the lazy dog", ["carefully"]),
                                           ("The quick brown fox jumps over the extremely lazy dog", ["extremely"])])
def test_a_skipped_word_leaves_its_neighbors_alone(scorers, tts, text, missing):
    s, wav = scorers("en"), tts(TEXT)
    whole = {w.text: w.prob for w in s.score(wav, TEXT).words}
    r = s.score(wav, text)
    assert [w.text for w in r.words if w.omitted] == missing
    assert all(w.prob > 0.5 for w in r.words if not w.omitted and whole.get(w.text, 0) > 0.8)
    assert [w.text for w in r.words] == text.split() and 0 < r.completeness < 1
    assert [a.start <= b.start for a, b in zip(r.words, r.words[1:])] == [True] * (len(r.words) - 1)
    again = s.rescore(r, 0.5)
    assert [round(w.prob, 9) for w in again.words] == [round(w.prob, 9) for w in r.words]
    assert [w.text for w in s.timings(wav, text).words if not w.found] == missing


def test_a_right_reading_loses_no_word(scorers, tts):
    from pronunciada.unread import skipped

    r = scorers("en").score(tts(TEXT), TEXT)
    c = r._pronunciada
    assert not any(w.omitted for w in r.words) and not c.get("unread")
    assert skipped(c["lpa"], c["ref"], c["ev"], lambda x: 1.0) is None
    assert skipped(c["lpa"], c["ref"], c["ev"], lambda x: 0.0) is None            # all of them missing: another text, which is not this rule's


def test_a_number_said_another_way_is_not_skipped_and_one_left_out_is(scorers, tts):
    s = scorers("en")
    r = s.score(tts("We moved to the city in two thousand thirteen with the children"), "We moved to the city in 2013 with the children")
    assert not any(w.omitted for w in r.words) and all(w.prob > 0.5 for w in r.words)
    r = s.score(tts("We moved to the city with the children"), "We moved to the city 2013 with the children")
    assert [w.text for w in r.words if w.omitted] == ["2013"]


def test_syllable_stress_passes_where_the_word_does():
    from pronunciada.scorer import _syllable_stress

    assert _syllable_stress(None) is None
    assert _syllable_stress(0.1) == pytest.approx(0.5, abs=0.01) and _syllable_stress(0.24) > 0.5 and _syllable_stress(0.02) < 0.5


def test_a_failed_word_has_no_top_grade(scorers, tts):
    from pronunciada.core import phones_for, reference_from_target

    t = phones_for("Guten Morgen, wie geht es Ihnen?", "de")
    y = t["words"][1]["syllables"]
    y[0]["stress"], y[1]["stress"] = 0, 1
    s = scorers("de")
    r = s.score(tts("Good morning everybody, how are you doing today?"), reference_from_target(t, "de"))
    for w in r.words:
        if w.prob < 0.45 and w.score is not None:
            assert w.score < 0.94


@pytest.mark.parametrize("chunked", [False, True])
def test_an_upload_that_was_cut_off_is_refused(chunked):
    import socket
    import threading

    from pronunciada.server import make_server

    class Never:
        def score(self, *a, **k):
            raise AssertionError("half a recording was scored")

    srv = make_server("127.0.0.1", 0, scorer_factory=lambda lang: Never())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        q = socket.create_connection(srv.server_address, timeout=10)
        size = b"Transfer-Encoding: chunked\r\n\r\n3e8\r\n" if chunked else b"Content-Length: 1000\r\n\r\n"
        q.sendall(b"POST /v1/score?text=a HTTP/1.1\r\nHost: x\r\n" + size + b"R" * 400)
        q.shutdown(socket.SHUT_WR)
        got = b""
        while part := q.recv(9999):
            got += part
    finally:
        srv.shutdown()
        srv.server_close()
    assert got.startswith(b"HTTP/1.1 400") and b"incomplete" in got


def test_a_short_word_skipped_with_a_long_one_is_missing_too(scorers, tts):
    r = scorers("en").score(tts("The quick brown fox jumps dog"), "The quick brown fox jumps over the lazy dog")
    gone = [w.text for w in r.words if w.omitted]
    assert "the" in gone and "dog" not in gone and "jumps" not in gone


def test_another_word_in_its_place_is_wrong_and_not_skipped(scorers, tts):
    s = scorers("en")
    r = s.score(tts("The quick brown elephant jumps over the lazy dog"), "The quick brown kangaroo jumps over the lazy dog")
    w = {x.text: x for x in r.words}
    assert w["kangaroo"].prob < 0.5 and w["kangaroo"].end - w["kangaroo"].start > 0.1          # its time is still shown
    assert all(x.prob > 0.5 for x in r.words if x.text != "kangaroo")


def test_the_heard_tone_agrees_with_the_verdict(scorers):
    from pronunciada.types import SyllableResult

    assert SyllableResult.__dataclass_fields__["tone_heard"]
    s = scorers("zh")
    r = s.score(np.zeros(32000, np.float32), "你好")
    assert all(y.tone_prob is None or y.tone_prob < 0.5 for w in r.words for y in w.syllables)


def test_the_total_of_a_short_prompt_is_not_taken_for_an_accent():
    from pronunciada.nativeness import learner_step

    a = {"accent": 0.2, "sounds": 0.04, "median": 5.98, "spread": 0.41}
    short = learner_step(-6.0, 4.0, a, 8)                       # a native "es Colombia"
    assert short > learner_step(-6.0, 4.0, a) + 0.05
    for count in (60, 90, 400):
        assert learner_step(-6.0, 4.0, a, count) == learner_step(-6.0, 4.0, a)
    assert learner_step(-6.0, 4.0, a, 20) > learner_step(-6.0, 4.0, a, 40)


def test_a_sentence_of_five_words_does_not_pass_with_one_missing(scorers, tts):
    r = scorers("en").score(tts("My sister likes coffee"), "My younger sister likes coffee")
    assert [w.text for w in r.words if w.omitted] == ["younger"] and r.prob < 0.5
    assert all(w.prob > 0.5 for w in r.words if w.text != "younger")


def test_a_word_that_was_not_said_has_no_good_stress(scorers, tts):
    r = scorers("en").score(tts("My sister likes coffee very much"), "My sister Amanda likes coffee very much")
    w = next(w for w in r.words if w.text == "Amanda")
    assert w.omitted and (w.stress_prob is None or w.stress_prob < 0.5)
    assert all(y.stress_prob is None or y.stress_prob < 0.5 for y in w.syllables)


def test_loud_float_samples_after_silence_are_no_integers():
    from pronunciada.audio import load_audio

    x = np.concatenate([np.zeros(5000), 6 * np.sin(np.arange(16000) / 9)]).astype(np.float32)
    assert abs(np.abs(load_audio(x)).max() - 1) < 0.01
    y = np.concatenate([np.zeros(5000), np.round(12000 * np.sin(np.arange(16000) / 9))]).astype(np.float32)
    assert abs(np.abs(load_audio(y)).max() - 12000 / 32768) < 0.01


def test_a_wav_whose_header_was_never_finished(tmp_path):
    import io

    import soundfile as sf

    from pronunciada.audio import load_audio

    x = (0.3 * np.sin(np.arange(16000) / 9)).astype(np.float32)
    for kind in ("PCM_16", "FLOAT"):
        f = io.BytesIO()
        sf.write(f, x, 16000, format="WAV", subtype=kind)
        whole = f.getvalue()
        at = whole.index(b"data") + 4
        broken = whole[:at] + b"\0\0\0\0" + whole[at + 4:]
        (tmp_path / "a.wav").write_bytes(broken)
        for src in (broken, str(tmp_path / "a.wav"), io.BytesIO(broken)):
            assert np.allclose(load_audio(src), load_audio(whole), atol=1e-4)
    f = io.BytesIO()
    sf.write(f, x[:0], 16000, format="WAV")
    assert load_audio(f.getvalue()).size == 0                     # a take that is empty stays empty


def test_live_refuses_integers_it_would_misread(scorers):
    live = scorers("en").live("hello")
    live.feed(np.zeros(160, np.int16))
    live.feed([0, 120, -300])
    with pytest.raises(ValueError, match="16-bit"):
        live.feed(np.full(160, 2**30, np.int32))
    with pytest.raises(ValueError):
        scorers("en").live("😀")


@pytest.mark.parametrize("said, text", [("We leave on July first", "We leave on July 1"), ("It costs three fifty", "It costs $3.50"), ("room two oh five", "room 205"),
                                        ("The dates are May first, June sixth and July tenth", "The dates are May 1, June 6 and July 10")])
def test_the_sentence_passes_with_a_number_read_in_another_way(scorers, tts, said, text):
    r = scorers("en").score(tts(said), text)
    assert all(w.prob > 0.5 and not w.omitted for w in r.words)
    assert r.prob > 0.5 and r.completeness == 1.0 and r.scores["accuracy"] > 0.6
    again = scorers("en").rescore(r, 0.5) if hasattr(scorers("en"), "rescore") else r
    assert abs(again.prob - r.prob) < 1e-6


def test_a_wrong_number_still_fails_the_sentence(scorers, tts):
    r = scorers("en").score(tts("It costs four eighty"), "It costs $3.50")
    assert r.prob < 0.5


def test_silence_has_no_good_tone_or_stress(scorers):
    for lang, text in (("en", "banana"), ("zh", "你好"), ("es", "mañana por la noche")):
        r = scorers(lang).score(np.zeros(32000, np.float32), text)
        for w in r.words:
            assert w.omitted
            for x in (w, *(w.syllables or [])):
                assert all(q is None or q < 0.01 for q in (x.stress_prob, x.tone_prob))
