"""The second listen to doubtful words (pronunciada/again.py, issue #27)."""
import types

import numpy as np
import pytest

import pronunciada
from pronunciada import again as A


def _res(*probs):
    return types.SimpleNamespace(words=[types.SimpleNamespace(prob=p, tone_prob=None, syllables=None,
                                                              phones=[types.SimpleNamespace(prob=p)]) for p in probs])


def test_only_doubtful_words_are_heard_again():
    assert A.doubtful(_res(0.001, 0.02, 0.3, 0.79, 0.8, 0.99)) == [2, 3]


def test_the_change_fades_out_where_the_band_ends():
    assert A.share(0.02) == A.share(0.8) == A.share(0.9) == 0.0
    assert A.share(0.04) == pytest.approx(1) and A.share(0.5) == 1 and A.share(0.7) == pytest.approx(1)
    first = _res(0.7999)
    A.apply(first.words, A.steps(first, [(_res(0.1), [0]), (_res(0.1), [0])]))
    assert first.words[0].prob == pytest.approx(0.7999, abs=1e-3)


def test_the_listens_are_averaged_in_log_odds():
    first = _res(0.5, 0.5)
    A.apply(first.words, A.steps(first, [(_res(0.9, 0.9), [1]), (_res(0.9, 0.9), [1])]))
    assert first.words[0].prob == 0.5
    assert first.words[1].prob == pytest.approx(1 / (1 + 9 ** (-2 / 3)))
    assert first.words[1].phones[0].prob == pytest.approx(first.words[1].prob)
    assert first.words[1].tone_prob is None


def test_a_third_listen_only_where_the_first_two_disagree():
    assert A.unsettled(_res(0.5, 0.5, 0.5), _res(0.6, 0.9, 0.1), [0, 1, 2]) == [1, 2]
    assert A.CONTEXT >= 40          # with 24 rows of context twice as many learner words pass or fail by where the clip begins
    first = _res(0.5, 0.5)
    A.apply(first.words, A.steps(first, [(_res(0.6, 0.9), [0, 1]), (_res(0.01, 0.9), [1])]))
    assert first.words[0].prob == pytest.approx(1 / (1 + 1.5 ** -0.5))          # the listen that was not for it is left out
    assert first.words[1].prob == pytest.approx(1 / (1 + 9 ** (-2 / 3)))


def test_nearby_words_are_heard_together():
    ev = types.SimpleNamespace(slots=[types.SimpleNamespace(start_frame=a, end_frame=a + 5) for a in (20, 60, 400)])
    ref = types.SimpleNamespace(words=[types.SimpleNamespace(phones=(k, k + 1)) for k in range(3)])
    assert A.spans(ev, ref, [0, 1, 2], 410) == [(10, 75), (390, 410)]


@pytest.mark.model
def test_aligning_only_the_changed_rows_gives_the_same_evidence(tts):
    """The sounds around a word that was heard again are aligned alone: as good as aligning the whole recording."""
    from pronunciada.align import realign, score_references
    from pronunciada.core import phones_for, reference_from_target

    sc = pronunciada.Scorer("en", threads=1)
    wav = tts("The quick brown fox jumps over the lazy dog")
    ref = reference_from_target(phones_for("The quick brown fox jumps over the lazy dog", "en"))
    lp = np.array(sc.am.posteriors_from_features(sc.am._features(wav)))
    old = score_references([lp], ref, insertion=(True,))
    for i in range(len(ref.words)):
        a, b = A.spans(old[0], ref, [i], len(lp))[0]
        new, _ = A.listen(sc.am, wav, a, b, A.SHIFTS[0], (0, 0))
        x = lp.copy()
        x[a:b] = new
        part, whole = realign(old, [x], ref, [(a, b)], insertion=(True,))[0], score_references([x], ref, insertion=(True,))[0]
        assert part.free_tokens == whole.free_tokens
        for p, q in zip(part.slots, whole.slots):
            assert (p.start_frame, p.end_frame) == (q.start_frame, q.end_frame)
            assert p.llr_sub == pytest.approx(q.llr_sub, abs=0.5) and p.llr_del == pytest.approx(q.llr_del, abs=0.5)
    same = realign(old, [lp], ref, [], insertion=(True,))[0]
    assert [q.llr_sub for q in same.slots] == [q.llr_sub for q in old[0].slots]


@pytest.mark.model
def test_without_a_shift_the_same_rows_come_back(tts):
    sc = pronunciada.Scorer("en", threads=1)
    wav = tts("The quick brown fox jumps over the lazy dog")
    x = np.concatenate([wav, np.zeros(A.ROW + 160, np.float32)])
    whole = np.exp(sc.am.posteriors_from_features(sc.am._features(x)))
    for a in range(56, 64):                       # wherever the cut falls, on an even or an odd row
        part, _ = A.listen(sc.am, wav, a, a + 30, 0, (0, 0))
        assert (np.abs(np.exp(part) - whole[a:a + 30]).max(1) > 0.3).sum() <= 3


@pytest.mark.model
def test_a_wrong_word_is_heard_again_and_a_clear_reading_costs_nothing(tts, monkeypatch):
    sc = pronunciada.Scorer("en", threads=2)
    wav = tts("The quick brown fox jumps over the lazy dog")
    heard = []
    real = sc.am._hear
    monkeypatch.setattr(sc.am, "_hear", lambda *a, **k: heard.append(1) or real(*a, **k))
    good = sc.score(wav, "The quick brown fox jumps over the lazy dog")
    assert all(w.prob >= A.BAND[1] for w in good.words) and len(heard) == 1
    # what the first listen says, and what comes out
    text = "The thick brown box jumps under the lazy fog"
    monkeypatch.setenv("PRONUNCIADA_AGAIN", "0")
    once = sc.score(wav, text)
    monkeypatch.delenv("PRONUNCIADA_AGAIN")
    twice = sc.score(wav, text)
    for a, b in zip(once.words, twice.words):
        if not A.BAND[0] < a.prob < A.BAND[1]:
            assert b.prob == pytest.approx(a.prob, abs=1e-6)
    monkeypatch.undo()
