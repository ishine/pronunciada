"""pronunciada.timings: word and sound times of a recording, and a playback range for each word.

The tests of clip_ranges need nothing. The others run on the sample clips of site/samples and are
skipped without them."""
import json
from pathlib import Path

import numpy as np
import pytest

from pronunciada.timing import clip_ranges

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "site" / "samples"
NAMES = sorted(p.stem for p in SAMPLES.glob("*.json"))
_SCORERS: dict = {}


needs_model = pytest.mark.skipif(not SAMPLES.is_dir(), reason="needs the sample clips")


def _scorer(lang):
    from pronunciada import Scorer

    if lang not in _SCORERS:
        _SCORERS[lang] = Scorer(lang, threads=1)
    return _SCORERS[lang]


def _sample(name):
    meta = json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))["meta"]
    return meta["lang"], meta["text"], str(SAMPLES / f"{name}.mp3")


# ----------------------------------------------------------------------------- playback ranges

def test_clip_is_the_word_plus_padding_and_stays_in_the_recording():
    words = [(0.02, 0.50), (0.50, 0.90), (0.90, 1.40)]
    c = clip_ranges(words, 1.42, padding=0.05, short_word=0.0)
    assert c[0] == (0.0, pytest.approx(0.55), 0, 0)            # cannot start before the recording
    assert c[1] == (pytest.approx(0.45), pytest.approx(0.95), 1, 1)
    assert c[2] == (pytest.approx(0.85), 1.42, 2, 2)           # cannot run past its end


def test_clip_does_not_cross_a_pause_into_the_next_word():
    words = [(0.10, 0.50), (0.52, 0.90)]                       # 20 ms of pause between them
    c = clip_ranges(words, 1.0, padding=0.05, short_word=0.0, max_cross=0.0)
    assert c[0][1] == pytest.approx(0.52)
    assert c[1][0] == pytest.approx(0.50)


def test_a_short_word_is_played_with_a_neighbor():
    words = [(0.10, 0.50), (0.50, 0.56), (0.56, 1.00)]         # the middle word is 60 ms long
    c = clip_ranges(words, 1.2, padding=0.0, short_word=0.12)
    assert c[1][2:] == (1, 2) and c[1][:2] == (pytest.approx(0.50), pytest.approx(1.00))
    assert c[0][2:] == (0, 0) and c[2][2:] == (2, 2)
    last = clip_ranges([(0.10, 0.50), (0.50, 0.56)], 1.0, padding=0.0, short_word=0.12)
    assert last[1][2:] == (0, 1)                               # no next word: joined with the one before
    alone = clip_ranges([(0.10, 0.16)], 1.0, padding=0.0, short_word=0.12)
    assert alone[0][2:] == (0, 0)                              # nothing to join with
    off = clip_ranges(words, 1.2, padding=0.0, short_word=0.0)
    assert off[1][2:] == (1, 1)


def test_a_word_that_was_not_found_has_no_clip_and_is_not_joined():
    words = [(0.10, 0.50), None, (0.80, 0.86)]
    c = clip_ranges(words, 1.0, padding=0.02, short_word=0.12)
    assert c[1] is None
    assert c[2][2:] == (2, 2)                                  # a pause before it: not joined across the gap
    assert c[0][2:] == (0, 0)


# ----------------------------------------------------------------------------- on recordings

@needs_model
@pytest.mark.parametrize("name", NAMES)
def test_times_are_ordered_and_match_score_word_for_word(name):
    lang, text, path = _sample(name)
    sc = _scorer(lang)
    res = sc.timings(path, text)
    scored = sc.score(path, text)
    assert [w.text for w in res.words] == [w.text for w in scored.words]
    assert [len(w.sounds) for w in res.words] == [len(w.phones) for w in scored.words]
    assert res.fits is True and 0.0 <= res.found <= 1.0
    last = 0.0
    for i, w in enumerate(res.words):
        if not w.found:
            assert w.start is None and w.end is None and w.clip_start is None
            continue
        assert 0.0 <= w.start < w.end <= res.duration
        assert w.start >= last - 1e-6
        last = w.end
        assert 0.0 <= w.clip_start <= w.start and w.end <= w.clip_end <= res.duration
        a, b = w.clip_words
        assert a <= i <= b
        t = w.start
        for s in w.sounds:
            if s.start is not None:
                assert t - 1e-6 <= s.start <= s.end <= w.end + 1e-6
                t = s.end
    json.dumps(res.to_dict())


@needs_model
def test_timings_do_not_change_a_score():
    lang, text, path = _sample("en-clean")
    sc = _scorer(lang)
    before = sc.score(path, text)
    sc.timings(path, text)
    after = sc.score(path, text)
    assert before.prob == after.prob
    assert [w.prob for w in before.words] == [w.prob for w in after.words]


@needs_model
def test_the_wrong_text_does_not_fit():
    lang, _, path = _sample("en-clean")
    sc = _scorer(lang)
    res = sc.timings(path, "Seventeen purple elephants quietly negotiated a mortgage in Luxembourg yesterday")
    assert res.fits is False
    silent = sc.timings(np.zeros(32000, np.float32), "hello there")
    assert silent.fits is False and not any(w.found for w in silent.words)
    assert all(w.clip_start is None for w in silent.words)


@needs_model
def test_a_word_that_was_not_said_has_no_time():
    lang, text, path = _sample("en-learner-1")
    sc = _scorer(lang)
    words = text.split()
    extra = " ".join(words[:2] + ["sunny"] + words[2:])
    res = sc.timings(path, extra)
    assert res.words[2].text.lower() == "sunny"
    assert res.words[2].found is False and res.words[2].start is None
    assert res.fits is True
    plain = sc.timings(path, text)
    rest = [w for i, w in enumerate(res.words) if i != 2]
    for a, b in zip(rest, plain.words):                        # the other words keep their times
        if a.found and b.found:
            assert abs(a.start - b.start) < 0.06 and abs(a.end - b.end) < 0.06
    unchecked = sc.timings(path, extra, check=False)
    assert unchecked.fits is None and unchecked.words[2].found is True


@needs_model
def test_padding_and_short_word_arguments():
    lang, text, path = _sample("en-clean")
    sc = _scorer(lang)
    tight = sc.timings(path, text, padding=0.0, short_word=0.0)
    wide = sc.timings(path, text, padding=0.2, short_word=0.0)
    for a, b in zip(tight.words, wide.words):
        assert (a.start, a.end) == (b.start, b.end)
        assert a.clip_words == b.clip_words and a.clip_words[0] == a.clip_words[1]
        assert b.clip_start <= a.clip_start and a.clip_end <= b.clip_end
    assert tight.words[0].clip_start == tight.words[0].start


@needs_model
def test_one_call_function_and_bytes_input():
    import pronunciada

    lang, text, path = _sample("en-clean")
    res = pronunciada.timings(Path(path).read_bytes(), text, lang, threads=1)
    assert isinstance(res, pronunciada.TimingResult)
    assert res.words and all(isinstance(w, pronunciada.WordTiming) for w in res.words)


def test_timing_module_imports_without_torch():
    import subprocess
    import sys

    code = "import sys, pronunciada, pronunciada.timing; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert out.stdout.strip() == "False", out.stderr


@needs_model
def test_a_long_recording_done_in_pieces_gives_the_same_times(monkeypatch):
    from pronunciada.audio import load_audio

    lang, text, path = _sample("en-clean")
    sc, wav = _scorer(lang), load_audio(path)
    n = int(np.ceil(35 * 16000 / len(wav)))                               # both paths cut at 30 s or before
    long, words = np.concatenate([wav] * n), " ".join([text.rstrip(".")] * n)
    a = sc.timings(long, words, check=False)
    calls = []
    from ciada import aligner

    whole = aligner._align_short
    monkeypatch.setattr(aligner, "LONG", 1e9)
    monkeypatch.setattr(aligner, "_align_short", lambda *a: calls.append(1) or whole(*a))
    b = sc.timings(long, words, check=False)
    assert calls                                                          # the second time in one piece
    d = [abs(x.start - y.start) for x, y in zip(a.words, b.words) if x.found and y.found]
    assert len(d) == len(a.words) and np.percentile(d, 95) < 0.02


@needs_model
def test_ciada_places_the_edges():
    from pronunciada import timing

    lang, text, path = _sample("en-clean")
    sc = _scorer(lang)
    new = sc.timings(path, text)
    assert "model" not in new.timing_ms                                   # Ciada listens itself
    ref = sc.g2p(text)
    from pronunciada.audio import load_audio

    direct = timing.ciada_edges(ref, load_audio(path))
    assert new.words[1].start == pytest.approx(direct[ref.words[1].phones[0]][0], abs=1e-3)
    left_out = timing.ciada_edges(ref, load_audio(path), skip_words=[0])
    assert all(left_out[i] is None for i in range(*ref.words[0].phones))
    assert all(left_out[i] is not None for i in range(*ref.words[1].phones))
    assert not any(timing.ciada_edges(ref, load_audio(path)[8000:9600]))  # no room for the text
    for nothing in (np.zeros(0), np.zeros(800), np.full(16000, 0.1)):
        assert not any(timing.ciada_edges(ref, nothing))


@needs_model
def test_a_fault_inside_ciada_is_not_taken_for_a_wrong_text(monkeypatch):
    import ciada
    from ciada.aligner import TOO_SHORT

    lang, text, path = _sample("en-clean")
    sc = _scorer(lang)

    def fails(message):
        def align(*args, **kwargs):
            raise ValueError(message)
        return align

    monkeypatch.setattr(ciada, "align", fails("a fault"))
    with pytest.raises(ValueError, match="a fault"):
        sc.timings(path, text)
    monkeypatch.setattr(ciada, "align", fails(TOO_SHORT))
    assert sc.timings(path, text).fits is False


@needs_model
def test_threads_reach_ciada(monkeypatch):
    from ciada import network, speech

    from pronunciada import timing
    from pronunciada.audio import load_audio

    lang, text, path = _sample("en-clean")
    ref, wav = _scorer(lang).g2p(text), load_audio(path)
    for module in (network, speech):
        monkeypatch.setattr(module, "THREADS", None)
    timing.ciada_edges(ref, wav)
    assert (network.THREADS, speech.THREADS) == (None, None)
    timing.ciada_edges(ref, wav, threads=2)
    timing.ciada_edges(ref, wav, threads=3)                               # the first limit stays
    assert (network.THREADS, speech.THREADS) == (2, 2)
