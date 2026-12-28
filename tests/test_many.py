"""score_many: many recordings at once give what score() gives one at a time."""
import numpy as np
import pytest

import pronunciada
from pronunciada.audio import AudioError


def clip(k):
    rng = np.random.default_rng(k)
    return (0.05 * rng.normal(size=16000 + 800 * k)).astype(np.float32)


def test_same_as_one_at_a_time_in_order():
    items = [(clip(k), "good morning") if k % 3 else (clip(k), "buenos días", "es") for k in range(9)]
    items[4] = ("no such file.wav", "hello")
    items[5] = ("only one",)
    got = pronunciada.score_many(items, workers=2)
    assert len(got) == 9
    assert isinstance(got[4], Exception) and isinstance(got[5], ValueError)
    for item, g in zip(items, got):
        if isinstance(g, Exception):
            continue
        one = pronunciada.score(item[0], item[1], *(item[2:] or ("en",)))
        assert g.prob == pytest.approx(one.prob, abs=1e-4)
        assert [w.text for w in g.words] == [w.text for w in one.words]


def test_few_recordings_stay_in_this_process(monkeypatch):
    from pronunciada import many

    monkeypatch.setattr(many, "ProcessPoolExecutor", None)
    assert pronunciada.score_many([]) == []
    (a,) = pronunciada.score_many([(clip(1), "good morning")])
    assert a.words[0].text == "good"


def test_results_are_small():
    import pickle

    (a,) = pronunciada.score_many([(clip(1), "good morning")])
    assert len(pickle.dumps(a)) < 50_000
    with pytest.raises(ValueError):
        a.contrast(0, 0)


def test_workers_must_be_positive():
    with pytest.raises(ValueError):
        pronunciada.score_many([], workers=0)
