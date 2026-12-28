"""Recordings longer than the speech model takes at once (20 s) are heard in windows."""
import numpy as np

from pronunciada.acoustic import CONTEXT, MAX_ROWS, WINDOW, AcousticModel, windows
from pronunciada.audio import load_audio


def test_windows_cover_every_row_once():
    for rows in (1001, 1100, 1101, 1499, 1600, 1601, 6000):
        w = windows(rows)
        assert w[0][2] == 0 and w[-1][3] == rows
        assert all(p[3] == q[2] for p, q in zip(w, w[1:]))
        for a, b, first, last in w:
            assert 0 <= a <= first < last <= b <= rows and b - a <= MAX_ROWS
            assert first == 0 or first - a == CONTEXT
            assert last - first <= WINDOW + CONTEXT


def test_a_long_recording_is_heard_as_its_parts():
    clip = load_audio("site/samples/en-clean.mp3")
    gap = np.zeros(-len(clip) % 320 + 8000 // 320 * 320, np.float32)
    one = np.concatenate([clip, gap])
    n = 1 + 22 * 16000 // len(one)
    m = AcousticModel(threads=1, embeddings="all")
    lp, layers = m.posteriors_from_features(m._features(np.tile(one, n)), return_embeddings=True)
    assert len(lp) > MAX_ROWS and all(len(v) == len(lp) for v in layers.values())
    assert np.allclose(np.exp(lp).sum(1), 1, atol=1e-3)
    k = 19 * 16000 // len(one)              # as many repeats as fit into one window
    said = [t for t, *_ in m.greedy(m.posteriors(np.tile(one, k)))]
    heard = [t for t, *_ in m.greedy(lp)]
    assert len(said) > 5 * k
    assert abs(len(heard) - n * len(said) / k) <= n + 2
