"""A second listen to doubtful words (issue #27).

The speech model gives one row for every 20 ms and works on pairs of rows, so where a recording begins decides which
slice of a sound each pair covers. For most words that changes nothing. For a doubtful one it can move the score a lot:
2 ms more silence in front of a clip once took a word from 0.14 to 0.93. So a word whose first probability lies in the
doubtful band is heard again with the pairs a third later and, unless that agrees with the first listen, once more with
the pairs a third earlier, only the part of the recording around it. The probabilities are averaged in log-odds, less
and less towards the ends of the band. Words outside the band, and recordings without such a word, are untouched and
cost nothing. PRONUNCIADA_AGAIN=0 turns it off.
"""
from __future__ import annotations

import math
import os

import numpy as np

ROW = 320                       # samples in a row
SHIFTS = (213, -213)            # samples by which the rows are moved for each further listen: a third of two rows either way
BAND = (0.02, 0.8)              # word probabilities that are listened to again
FULL = (0.04, 0.7)              # between these the further listens count in full; towards the edges of BAND they fade out
KEEP = 10                       # rows kept on each side of a word
BLOCK = 8                       # the speech model works on blocks of 2, 4 and 8 rows, so a cut has to fall on one of them
AGREE = 0.5                     # log-odds between the first two listens below which a word needs no third one
CONTEXT = 40                    # further rows the speech model hears on each side and that are dropped


def on() -> bool:
    return os.environ.get("PRONUNCIADA_AGAIN", "1").strip().lower() not in ("0", "off", "false", "no")


def doubtful(res) -> list[int]:
    return [i for i, w in enumerate(res.words) if BAND[0] < w.prob < BAND[1]]


def unsettled(res, again, idx) -> list[int]:
    """The words of `idx` that need a third listen."""
    return [i for i in idx if abs(_z(again.words[i].prob) - _z(res.words[i].prob)) >= AGREE]


def spans(ev, ref, idx, rows: int) -> list[tuple[int, int]]:
    """Rows [a, b) to hear again: the words with KEEP rows on each side, joined where hearing them apart would
    cost more than hearing them together."""
    out: list[list[int]] = []
    for i in idx:
        a, b = ref.words[i].phones
        s = [ev.slots[k] for k in range(a, b)]
        lo = max(0, min(q.start_frame for q in s) - KEEP)
        hi = min(rows, max(q.end_frame for q in s) + KEEP)
        if out and lo - out[-1][1] <= 2 * CONTEXT:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out if b > a]


def listen(am, wav, a: int, b: int, shift: int, pads, heads=()):
    """The model's rows [a, b) of `wav` with the row grid moved `shift` samples earlier in the recording."""
    rows = math.ceil(len(wav) / ROW)
    first, last = a - CONTEXT, min(rows, b + CONTEXT)
    first = max(0, first - (first + pads[0]) % BLOCK) if first > 0 else 0       # a cut on the model's own blocks
    k = (pads[0] or (1 if heads else BLOCK)) if first == 0 else 0      # whole rows of silence before the recording
    m = max(1, pads[1]) if last == rows else 0
    lo, hi = (first - k) * ROW - shift, (last + m) * ROW + 160 - shift
    x = np.zeros(hi - lo, np.float32)
    s, e = max(lo, 0), min(hi, len(wav))
    x[s - lo:e - lo] = wav[s:e]
    skip = a - first + k
    outs = []
    for h in heads or (None,):
        y = x if h is None else np.concatenate([h, x])
        n = skip + (0 if h is None else len(h) // ROW)
        lp, emb = am.posteriors_from_features(am._features(y), return_embeddings=True)
        outs.append((lp[n:n + b - a], {q: v[n:n + b - a] for q, v in emb.items()}))
    if len(outs) == 1:
        return outs[0]
    st = np.stack([o[0] for o in outs]).astype(np.float64)
    mx = st.max(0)
    return (mx + np.log(np.exp(st - mx).mean(0))).astype(np.float32), {
        q: np.mean([o[1][q] for o in outs], 0).astype(np.float32) for q in outs[0][1]}


def _z(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _change(first, more):
    """What to add to the log-odds of `first` so that it becomes the mean of all listens; None without a value."""
    if first is None or any(q is None for q in more):
        return None
    return float(np.mean([_z(first)] + [_z(q) for q in more])) - _z(first)


def share(p: float) -> float:
    """How much of the change a word of probability `p` takes, so that no score jumps where BAND ends."""
    return min(max(min((p - BAND[0]) / (FULL[0] - BAND[0]), (BAND[1] - p) / (BAND[1] - FULL[1])), 0.0), 1.0)


def steps(first, more) -> dict:
    """The change in log-odds of each word heard again, of its sounds and of its syllables. more: for every further
    listen its result and the words it was for."""
    out = {}
    for i in more[0][1]:
        w, o = first.words[i], [r.words[i] for r, words in more if i in words]
        part = share(w.prob)

        def _step(p, q):
            d = _change(p, q)
            return None if d is None else part * d

        out[i] = dict(word=_step(w.prob, [x.prob for x in o]),
                      phones=[_step(p.prob, [x.phones[k].prob for x in o]) for k, p in enumerate(w.phones)],
                      syllables=[(_step(y.prob, [x.syllables[k].prob for x in o]),
                                  _step(y.tone_prob, [x.syllables[k].tone_prob for x in o]))
                                 for k, y in enumerate(w.syllables or [])],
                      tone=_step(w.tone_prob, [x.tone_prob for x in o]))
    return out


def move(p, d):
    if p is None or d is None:
        return p
    z = _z(p) + d
    return min(max(1 / (1 + math.exp(-z)), 1e-4), 1 - 1e-4)


def apply(words, st: dict) -> None:
    for i, d in st.items():
        w = words[i]
        w.prob, w.tone_prob = move(w.prob, d["word"]), move(w.tone_prob, d["tone"])
        for p, x in zip(w.phones, d["phones"]):
            p.prob = move(p.prob, x)
        for y, (a, b) in zip(w.syllables or [], d["syllables"]):
            y.prob, y.tone_prob = move(y.prob, a), move(y.tone_prob, b)
