"""Recordings and prompts that once gave a wrong answer: a reader who stops early, speech of another text, noise and silence
around the speech, a slammed door, long recordings. On the committed sample recordings (real speakers)."""
import io
import json

import numpy as np
import pytest
from test_samples import NAMES, SAMPLES, _sample, _scorer

import pronunciada
from pronunciada.audio import SAMPLE_RATE, load_audio, loud_level, speech_frames

pytestmark = pytest.mark.skipif(not SAMPLES.is_dir(), reason="needs the sample clips")
R = SAMPLE_RATE
LANGS = {json.loads((SAMPLES / f"{n}.json").read_text(encoding="utf-8"))["meta"]["lang"]: n
         for n in reversed(NAMES) if "learner" not in n}


def _noise(seconds, db, seed=0):
    return np.random.default_rng(seed).normal(0, 10 ** (db / 20), int(seconds * R)).astype(np.float32)


def _long_enough():
    out = []
    for lang, n in sorted(LANGS.items()):
        meta = json.loads((SAMPLES / f"{n}.json").read_text(encoding="utf-8"))["meta"]
        if len(meta["text"].split()) >= 7 or lang in ("ja", "zh"):
            out.append(n)
    return out


def _half(name):
    """(scorer, text, words read, the recording cut 60 ms after the word in the middle)"""
    lang, text, path = _sample(name)
    sc, wav = _scorer(lang), load_audio(path)
    words = sc.score(wav, text).words
    k = len(words) // 2
    return sc, text, words[:k], wav[:int((words[k - 1].end + 0.06) * R)]


@pytest.mark.parametrize("name", _long_enough())
@pytest.mark.parametrize("behind", ["nothing", "zeros", "room"])
def test_a_reader_who_stops_early_keeps_the_words_they_said(name, behind):
    sc, text, said, cut = _half(name)
    tail = {"nothing": np.zeros(0, np.float32), "zeros": np.zeros(2 * R, np.float32), "room": _noise(2, -60)}[behind]
    got = sc.score(np.concatenate([cut, tail]), text).words
    lost = [w.text for w, g in zip(said, got) if w.prob >= 0.8 and g.prob < 0.5]
    assert len(lost) <= 0.12 * len(said) + 1, lost
    unsaid = got[len(said):]
    assert sum(w.prob >= 0.5 for w in unsaid) <= 0.2 * len(unsaid) + 1
    assert all(w.prob < 0.5 for w in got if w.omitted)


@pytest.mark.parametrize("name", _long_enough())
def test_nothing_in_a_word_marked_omitted_looks_well_said(name):
    sc, text, said, cut = _half(name)
    res = sc.score(cut, text)
    gone = [w for w in res.words if w.omitted]
    assert gone
    for w in gone:
        assert all(p.prob <= w.prob and not p.score for p in w.phones)
        assert all((y.tone_prob or 0) <= w.prob for y in w.syllables)
        assert w.score in (0, None)


@pytest.mark.parametrize("name", _long_enough())
def test_a_slammed_door_or_a_quiet_ending_does_not_erase_words(name):
    lang, text, path = _sample(name)
    sc, wav = _scorer(lang), load_audio(path)
    clean = sc.score(wav, text).words
    door = np.concatenate([_noise(0.3, -6), np.zeros(R // 10, np.float32), wav * 0.1])
    quiet = wav.copy()
    quiet[int(clean[-3].start * R):] *= 10 ** (-25 / 20)
    for v in (door, quiet):
        got = sc.score(v, text).words
        assert sum(g.omitted and not w.omitted for w, g in zip(clean, got)) <= 1


def test_one_word_against_a_recording_of_a_sentence_fails():
    for lang, word in (("en", "day"), ("de", "Haus"), ("fr", "maison"), ("es", "casa"), ("ru", "дом"), ("it", "casa")):
        if lang not in LANGS:
            continue
        _, text, path = _sample(LANGS[lang])
        if word.lower() in text.lower():
            continue
        res = _scorer(lang).score(path, word)
        assert res.prob < 0.5, (lang, res.prob)


def test_a_word_said_twice_is_still_that_word():
    lang, text, path = _sample("en-learner-1")
    sc, wav = _scorer(lang), load_audio(path)
    w = max((w for w in sc.score(wav, text).words if w.prob > 0.9), key=lambda w: w.end - w.start)
    one = wav[max(0, int((w.start - 0.03) * R)):int((w.end + 0.03) * R)]
    gap = np.zeros(int(0.4 * R), np.float32)
    assert not any("much more speech" in x for x in sc.score(np.concatenate([gap, one, gap, one, gap]), w.text).warnings)


@pytest.mark.parametrize("name", NAMES[:6])
def test_rescoring_is_the_same_as_scoring(name):
    lang, text, path = _sample(name)
    sc = _scorer(lang)
    res = sc.score(path, text)
    last = None
    for s in (0.0, 0.3, 0.5, 0.8, 1.0):
        a, b = sc.rescore(res, s), sc.score(path, text, strictness=s)
        assert [w.prob for w in a.words] == [w.prob for w in b.words] and a.prob == b.prob
        now = [w.prob for w in a.words] + [a.prob]
        assert last is None or all(x <= y + 1e-9 for x, y in zip(now, last))
        last = now


def test_recordings_up_to_the_limit_are_scored(monkeypatch):
    lang, text, path = _sample("en-learner-1")
    sc, wav = _scorer(lang), load_audio(path)
    monkeypatch.setenv("PRONUNCIADA_MAX_AUDIO_S", str(len(wav) / R))
    assert sc.score(wav, text).words                              # speech up to the edge: silence is added for the later passes
    with pytest.raises(ValueError, match="the limit is"):
        sc.score(np.concatenate([wav, np.zeros(R // 10, np.float32)]), text)


def test_a_small_file_that_holds_hours_is_refused_before_it_is_unpacked(monkeypatch):
    import soundfile as sf

    b = io.BytesIO()
    sf.write(b, np.zeros(600 * 16000, np.float32), 16000, format="FLAC")
    monkeypatch.setattr(sf.SoundFile, "read", lambda *a, **k: pytest.fail("unpacked"))
    with pytest.raises(ValueError, match="600 s long; the limit is 120 s"):
        load_audio(b.getvalue(), max_s=120)


# ---------------------------------------------------------------------------- loudness, without the models

def _word(seconds=0.5, db=-20):
    t = np.arange(int(seconds * R)) / R
    return (10 ** (db / 20) * 1.4 * np.sin(2 * np.pi * 180 * t) * np.minimum(1, 20 * np.minimum(t, seconds - t))).astype(np.float32)


@pytest.mark.parametrize("tail", [0, 2, 6, 10, 15, 60])
def test_long_silence_behind_a_word_is_not_noise(tail):
    from pronunciada.quality import check

    room = _noise(0.5, -65)
    q = check(np.concatenate([room, _word(), room, np.zeros(tail * R, np.float32)]), 2, "en")
    assert "too_noisy" not in q["issues"] and q["speech_s"] < 0.8


@pytest.mark.parametrize("zeros", [0, 1, 3, 20])
def test_a_few_digital_zeros_do_not_turn_the_room_into_speech(zeros):
    room = _noise(1.0, -50)
    wav = np.concatenate([np.zeros(zeros * 320, np.float32), room, _word(), room])
    lead, trail, n = speech_frames(wav)
    assert lead - zeros >= 48 and trail >= 48


def test_ordinary_recordings_keep_their_95th_percentile():
    db = np.concatenate([np.full(300, -60.0), np.linspace(-30, -18, 200)])
    assert loud_level(db) == np.percentile(db, 95)
    x = [loud_level(np.concatenate([np.full(k, -70.0), np.linspace(-30, -18, 25)])) for k in range(100, 2000, 20)]
    assert max(abs(a - b) for a, b in zip(x, x[1:])) < 5 and min(x) > -30       # no jump, and never the level of the silence


# ---------------------------------------------------------------------------- half a word, and a phrase with a word left out

def test_only_a_half_said_word_loses_points():
    from pronunciada.mismatch import half_said

    assert half_said([5, 4, -6, 3, 5, 4]) == 0                        # one sound left out in the middle
    assert half_said([4, 5, 3, 4, -7, -8]) == pytest.approx(5)        # the end was not said
    assert half_said([-7, -8, 3, 4, 4, 5]) == pytest.approx(5)        # nor the beginning
    assert half_said([-9, -9, 4]) == 0                                # too short to tell


@pytest.mark.model
def test_the_first_half_of_a_word_fails(tts):
    sc = pronunciada.Scorer("en", threads=1)
    wav = tts("Unbelievable")
    whole = sc.score(wav, "Unbelievable")
    assert whole.prob >= 0.5
    a, b = whole.words[0].phones[0].start, whole.words[0].phones[-1].end
    half = sc.score(wav[: int((a + 0.45 * (b - a)) * R)], "Unbelievable")
    assert half.prob < 0.5


@pytest.mark.model
@pytest.mark.parametrize("text", ["thank you elephant", "elephant thank you"])
def test_a_short_phrase_with_a_word_left_out_does_not_pass(tts, text):
    sc = pronunciada.Scorer("en", threads=1)
    assert sc.score(tts("elephant"), text).prob < 0.5 <= sc.score(tts(text), text).prob


@pytest.mark.parametrize("name", [n for n in NAMES if n.startswith("en-learner")])
def test_where_the_recording_begins_hardly_matters(name):
    """Issue 27. Without the second listen a word of the first recording moves by 0.46."""
    lang, text, path = _sample(name)
    wav = load_audio(path)
    probs = np.array([[w.prob for w in _scorer(lang).score(np.pad(wav, (R // 2 + k, R // 2 + 640 - k)), text).words]
                      for k in range(0, 640, 80)])
    assert (probs.max(0) - probs.min(0)).max() < 0.25
