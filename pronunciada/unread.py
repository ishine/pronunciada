"""A reading that leaves out whole stretches of the text: somebody who stops early, starts late, skips a line, or reads one
sentence of a paragraph.

Every sound of the text takes at least a moment in the alignment, so the sounds of a long stretch that was not read were
laid over the ones that were, and said words failed with the unsaid ones. So the sounds the speech model heard are first
compared with those of the text, and a stretch of at least LEAST_WORDS words and LEAST_SOUNDS sounds without a trace in the
recording is taken out. The rest is scored as if it were the whole text (`part`), and the words that were not read come back
as omitted (`put_back`). Shorter gaps are left to the alignment and its calibrators, which were fitted on them."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .types import PhoneResult, Reference, SentenceResult, SyllableResult, WordResult

# Of a complete reading the speech model hears about as many symbols as the text has, whoever reads and however slowly (in 82
# recordings of eight languages 0.79 at the least and 0.96 in the middle; with the last four words missing 0.8 in the middle).
# Only where it hears less than PARTLY of them is a stretch looked for.
PARTLY = 0.9
LEAST_WORDS, LEAST_SOUNDS = 3, 12
NOTHING = dict(llr_sub=0.0, llr_del=0.0, z_llr_sub=0.0, n_frames=0, peak_post=0.0)     # the evidence of a sound nobody looked for
SAME, OTHER, GAP = 1.0, -1.0, -0.7      # a heard symbol that is the one of the text, that is another one, and a symbol on one side only
LEAP, FAR = -5.0, -0.02                 # a stretch of the text left out, and each of its symbols
EDGE = 1.0                              # less for one at the beginning or the end: of two places that fit alike, somebody stopped early


def said_words(heard: Sequence[int], words: Sequence[Sequence[int]]) -> list[bool] | None:
    """Whether each word was read; None when no long stretch was left out. heard: the symbols the speech model heard;
    words: those of every word of the text."""
    text = np.array([s for w in words for s in w], dtype=np.int64)
    n = len(text)
    if len(words) <= LEAST_WORDS or not 0 < len(heard) < PARTLY * n:
        return None
    price = np.full(len(words) + 1, LEAP)                   # of a leap to each of the ends below
    ends = np.cumsum([0] + [len(w) for w in words])          # the symbols at which a word begins, and the end of the text
    price[-1] += EDGE
    at = np.arange(n + 1)
    rows = np.empty((len(heard) + 1, n + 1))

    def along(x: np.ndarray) -> np.ndarray:
        """x with the text gone on without the recording: symbol by symbol, or with a leap between words."""
        x = np.maximum.accumulate(x - GAP * at) + GAP * at
        before = np.append(x[ends[:1]] + EDGE, x[ends[1:]]) - FAR * ends
        x[ends] = np.maximum(x[ends], np.maximum.accumulate(before) + FAR * ends + price)
        return np.maximum.accumulate(x - GAP * at) + GAP * at

    x = np.full(n + 1, -np.inf)
    x[0] = 0.0
    rows[0] = along(x)
    for i, h in enumerate(heard, 1):
        x = rows[i - 1] + GAP
        x[1:] = np.maximum(x[1:], rows[i - 1][:-1] + np.where(text == h, SAME, OTHER))
        rows[i] = along(x)
    # the way back: which words the best way leaped over
    def same(a, b):
        return np.abs(a - b) < 1e-6

    said = [True] * len(words)
    word_at = {int(e): k for k, e in enumerate(ends)}
    i, j = len(heard), n
    while i > 0 or j > 0:
        v = rows[i, j]
        if i and j and same(v, rows[i - 1, j - 1] + (SAME if text[j - 1] == heard[i - 1] else OTHER)):
            i, j = i - 1, j - 1
        elif i and same(v, rows[i - 1, j] + GAP):
            i -= 1
        elif j and same(v, rows[i, j - 1] + GAP):
            j -= 1
        else:
            b = word_at[j]
            before = rows[i, ends[:b]] + price[b] + FAR * (j - ends[:b])
            before[0] += EDGE
            a = k = int(np.flatnonzero(same(before, v))[-1])
            j = int(ends[k])
            if b - a >= LEAST_WORDS and ends[b] - ends[a] >= LEAST_SOUNDS:
                said[a:b] = [False] * (b - a)
    return None if all(said) or not any(said) else said


def part(ref: Reference, said: Sequence[bool]) -> Reference:
    """The reference with only the words that were said."""
    words, syllables, phones = [], [], []
    for w, on in zip(ref.words, said):
        if not on:
            continue
        s0, p0 = w.syllables[0] - len(syllables), w.phones[0] - len(phones)
        for y in ref.syllables[slice(*w.syllables)]:
            syllables.append(replace(y, word=len(words), phones=(y.phones[0] - p0, y.phones[1] - p0)))
        for x in ref.phones[slice(*w.phones)]:
            phones.append(replace(x, word=len(words), syllable=x.syllable - s0))
        words.append(replace(w, syllables=(w.syllables[0] - s0, w.syllables[1] - s0), phones=(w.phones[0] - p0, w.phones[1] - p0)))
    return replace(ref, words=words, syllables=syllables, phones=phones)


def put_back(res: SentenceResult) -> SentenceResult:
    """The result for `part(ref, said)` as one for `ref`, where res._pronunciada["unread"] is (ref, said)."""
    from .calibrate import P_CLIP as low

    ref, said = res._pronunciada["unread"]  # noqa: SLF001
    have, words, now = iter(res.words), [], 0.0
    graded = any(w.score is not None for w in res.words)
    sounds = any(x.score is not None for w in res.words for x in w.phones)
    characters = any(y.prob is not None for w in res.words for y in w.syllables)
    for w, on in zip(ref.words, said):
        if on:
            words.append(next(have))
            now = words[-1].end
            continue
        words.append(WordResult(
            w.text, low, now, now,
            [PhoneResult(x.ipa, low, now, now, dict(NOTHING, p_lenient=low, p_strict=low), score=0.0 if sounds else None) for x in ref.phones[slice(*w.phones)]],
            [SyllableResult(y.text, now, now, tone_expected=y.tone, stress_expected=y.stress, prob=low if characters else None)
             for y in ref.syllables[slice(*w.syllables)]],
            sounds_prob=low, present_prob=0.0, omitted=True, score=0.0 if graded else None))
    share = sum(said) / len(said)
    # the sentence cannot pass on the part that was read; the grades of the reading as a whole count what is missing as nothing
    p = min(res.prob, float(np.exp(np.mean([np.log(max(w.prob, 1e-4)) for w in words]))))
    out = replace(res, text=ref.text, prob=p, words=words, completeness=None if res.completeness is None else res.completeness * share,
                  scores={k: v * share if k in ("accuracy", "total") else v for k, v in res.scores.items()})
    out.audio = res._pronunciada.get("audio")  # noqa: SLF001  (a recording that may have been cut off keeps that remark)
    out._pronunciada = res._pronunciada  # noqa: SLF001
    return out


def place(cache: dict, word: int) -> int | None:
    """The place of a word of the text among the words that were scored; None when it was not read."""
    if not cache.get("unread"):
        return word
    said = cache["unread"][1]
    return sum(said[:word]) if said[word] else None


def whole(cache: dict) -> Reference:
    """The text as it was asked for."""
    return cache["unread"][0] if cache.get("unread") else cache["ref"]


def spread(cache: dict, values, fill, per_sound: bool = False):
    """Values for the words (or sounds) that were scored, with `fill` for those that were not read."""
    if values is None or not cache.get("unread"):
        return values
    ref, said = cache["unread"]
    on = np.repeat(said, [w.phones[1] - w.phones[0] for w in ref.words]) if per_sound else np.array(said)
    out = np.full(len(on), fill, dtype=np.asarray(values).dtype)
    out[on] = values
    return out


def scored(result: SentenceResult) -> tuple[SentenceResult, list[int]]:
    """The result with only the words that were scored, and the place of each in the text."""
    c = result._pronunciada  # noqa: SLF001
    if not c.get("unread"):
        return result, list(range(len(result.words)))
    at = [k for k, on in enumerate(c["unread"][1]) if on]
    out = replace(result, words=[result.words[k] for k in at])
    out._pronunciada = c  # noqa: SLF001
    return out, at
