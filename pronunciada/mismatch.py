"""Is this recording a reading of this text at all? Used in every language outside the ten core ones.

Those languages share one set of calibrators fitted on other languages, and on their own these gave another
sentence a passing probability in about one recording in ten (results/extended_languages.md). So the sounds the speech model
heard are compared with the sounds of the text by edit distance, against the best-fitting stretch of the
recording, so that saying more than the text costs nothing. The distance per sound of the text is the
mismatch: about 0.35 for native speakers, 0.75 for another sentence. Above a limit that native speakers
rarely reach, the log-odds of the sentence and of its words go down in proportion. Learners with a strong
accent get higher values than natives (up to about 0.65 for English learners whom raters accept), so the
penalty starts late and is gradual."""
from __future__ import annotations

import math

import numpy as np

SENTENCE, WORDS = 0.60, 0.66      # mismatch above which the sentence and the words lose log-odds
SHORT = 0.6                       # the limits are higher by this / the number of sounds
SLOPE = 40.0                      # log-odds lost per unit of mismatch above the limit
WARN = 0.05                       # this far above the sentence's limit, the result carries a warning
WARNING = "the recording does not seem to be a reading of this text"


# A word or a short phrase asked for, and a recording full of other speech: a few sounds find something like them in any
# sentence. People who say the word, even two or three times, stay below MUCH sounds heard for each sound of the text
# (after the first MUCH_FREE): in 890 recordings of one word all but three did, and 1,675 of 1,733 sentences did not.
MUCH, MUCH_FREE, MUCH_SLOPE = 3.0, 10, 2.0
MUCH_WARNING = "the recording holds much more speech than this text"


# One word asked for and only its beginning or its end said: the first or the last third of its sounds has no trace in the
# recording. In 516 recordings of whole words this fails one that passed; of words cut in the middle, 9 % still pass
# instead of 31 %.
HALF, HALF_SOUNDS = 2.5, 4


def half_said(llr_del) -> float:
    """Log-odds to take off a prompt of one word. llr_del: the evidence for each of its sounds against leaving it out."""
    n = len(llr_del)
    if n < HALF_SOUNDS:
        return 0.0
    m = max(2, -(-3 * n // 10))
    return max(0.0, -HALF - float(min(np.mean(llr_del[:m]), np.mean(llr_del[-m:]))))


def heard(lp: np.ndarray) -> np.ndarray:
    """The sounds the speech model heard, one after the other."""
    from .acoustic import NON_SPEECH

    ids = np.asarray(lp).argmax(-1) if len(lp) else np.zeros(0, np.int64)
    ids = ids[np.concatenate([[True], ids[1:] != ids[:-1]])] if len(ids) else ids
    return ids[ids >= NON_SPEECH]


def much_more(lp: np.ndarray, sounds: int) -> float:
    """Log-odds to take off a short text of so many sounds for the speech around it."""
    return MUCH_SLOPE * max(0.0, (len(heard(lp)) - MUCH_FREE) / sounds - MUCH) if sounds else 0.0


def mismatch(lp: np.ndarray, phones) -> tuple[float, int]:
    """(edits per symbol of the text, symbols of the text). phones: the reference's sounds in IPA."""
    from .text.ipa import to_ids

    want = [i for p in phones for i in to_ids(p)]
    said = heard(lp)
    if not want:
        return 0.0, 0
    at = np.arange(len(said) + 1)
    d = np.zeros(len(said) + 1)
    for i, c in enumerate(want, 1):
        a = np.empty(len(said) + 1)
        a[0] = i
        a[1:] = np.minimum(d[1:] + 1, d[:-1] + (said != c))
        d = np.minimum.accumulate(a - at) + at
    return float(d.min()) / len(want), len(want)


def penalties(m: float, n: int, one_word: bool) -> tuple[float, float]:
    """Log-odds to take off (the sentence, each word). A prompt of one word is judged as a sentence."""
    if not n:
        return 0.0, 0.0
    s = SLOPE * max(0.0, m - SENTENCE - SHORT / n)
    return s, s if one_word else SLOPE * max(0.0, m - WORDS - SHORT / n)


def lower(p: float, by: float) -> float:
    if by <= 0:
        return p
    q = min(max(p, 1e-6), 1 - 1e-6)
    return 1.0 / (1.0 + math.exp(-(math.log(q / (1 - q)) - by)))
