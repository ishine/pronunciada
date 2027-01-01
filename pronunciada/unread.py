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

LEAST_WORDS, LEAST_SOUNDS = 3, 12
NOTHING = dict(llr_sub=0.0, llr_del=0.0, z_llr_sub=0.0, n_frames=0, peak_post=0.0)     # the evidence of a sound nobody looked for
# The prices, in hundredths:
SAME, OTHER, GAP = 100, -100, -70       # a heard symbol that is the one of the text, that is another one, and a symbol on one side only
LEAP, FAR = -500, -2                    # a stretch of the text left out, and each of its symbols
# Less for one at the beginning, and less still at the end: where the text says something twice, somebody who read it once
# stopped early. (With both alike, one misheard word decided between the two.)
FIRST, LAST = 100, 300
# A stretch was left out where the recording goes on without it. If it holds other sounds in its place, more than FILLED of what
# the text has there, up to the next RUN sounds in a row that are those of the text, then somebody spoke, and noise or a second
# voice covers the words: they are left to the alignment.
FILLED, RUN = 0.5, 3
# Numbers do not count as words that left no trace: the speech model hears nothing in 5 to 8 % of the numbers that native
# speakers read out fast, where that is so for 0.5 % of other words.
# Of the symbols heard in a reading of a part of the text, 84 % are in the text at that place in the middle, and at the least about
# half without noise. Of another text, four times as long as the recording, 36 %, and 47 % at the most.
ALIKE = 0.45


def said_words(heard: Sequence[int], words: Sequence[Sequence[int]], numbers: Sequence[bool] = ()) -> list[bool] | None:
    """Whether each word was read; None when no long stretch was left out. heard: the symbols the speech model heard;
    words: those of every word of the text; numbers: whether each is written with digits."""
    return _search(heard, words, numbers)[0]


def _search(heard, words, numbers=()) -> tuple[list[bool] | None, float]:
    """said_words, and the share of the heard symbols that are those of the text."""
    text, heard = np.array([s for w in words for s in w], dtype=np.int64), np.array(heard, dtype=np.int64)
    n = len(text)
    if len(words) <= LEAST_WORDS or not len(heard):
        return None, 1.0
    ends = np.cumsum([0] + [len(w) for w in words])          # the symbols at which a word begins, and the end of the text
    gone = GAP * np.arange(n + 1, dtype=np.int32)            # the price of the text gone on without the recording
    # a leap from the beginning of a word and one to the beginning of a word (the last: the end), each symbol of the text counted
    off, to = (-FAR * ends).astype(np.int32), (FAR * ends + LEAP).astype(np.int32)
    off[0] += FIRST
    to[-1] += LAST
    fits = {int(h): np.where(text == h, SAME, OTHER).astype(np.int32) for h in np.unique(heard)}
    rows = np.empty((len(heard) + 1, n + 1), dtype=np.int32)

    def along(x: np.ndarray) -> None:
        """The text gone on without the recording: symbol by symbol, or with a leap between words."""
        x -= gone
        np.maximum.accumulate(x, out=x)
        here = x[ends] + gone[ends]
        far = np.maximum.accumulate(here + off) + to
        if (far > here).any():
            x[ends] = np.maximum(here, far) - gone[ends]
            np.maximum.accumulate(x, out=x)
        x += gone

    rows[0] = -(10**9)
    rows[0, 0] = 0
    along(rows[0])
    for i, h in enumerate(heard, 1):
        x, last = rows[i], rows[i - 1]
        np.add(last, GAP, out=x)
        np.maximum(x[1:], last[:-1] + fits[int(h)], out=x[1:])
        along(x)
    # the way back: the leaps of the best way, and its steps between them
    word_at = {int(e): k for k, e in enumerate(ends)}
    leaps, steps = [], []                   # steps: a heard symbol that is the text's (2), another heard one (1), one of the text only (0)
    i, j = len(heard), n
    while i > 0 or j > 0:
        v = rows[i, j]
        if i and j and v == rows[i - 1, j - 1] + (SAME if text[j - 1] == heard[i - 1] else OTHER):
            steps.append(2 if text[j - 1] == heard[i - 1] else 1)
            i, j = i - 1, j - 1
        elif i and v == rows[i - 1, j] + GAP:
            steps.append(1)
            i -= 1
        elif j and v == rows[i, j - 1] + GAP:
            steps.append(0)
            j -= 1
        else:
            b = word_at[j]
            a = int(np.flatnonzero(rows[i, ends[:b]] + off[:b] + to[b] == v)[-1])
            j = int(ends[a])
            leaps.append((a, b, len(steps)))
    said = [True] * len(words)
    for a, b, k in leaps:
        sounds = ends[b] - ends[a]
        sure = [len(words[k]) for k in range(a, b) if not (len(numbers) and numbers[k])]
        if len(sure) >= LEAST_WORDS and sum(sure) >= LEAST_SOUNDS and _others(steps[k:]) + _others(steps[:k][::-1]) < FILLED * sounds:
            said[a:b] = [False] * (b - a)
    return None if all(said) or not any(said) else said, steps.count(2) / len(heard)


def _others(steps: Sequence[int]) -> int:
    """The heard symbols from here to the next RUN in a row that are those of the text."""
    count = run = 0
    for s in steps:
        count += s > 0
        run = run + 1 if s == 2 else 0
        if run == RUN:
            return count - RUN
    return count


# One or two words skipped in the middle of a reading. The alignment finds them, but lays their sounds over the beginning or the end
# of their neighbors, and a third of the neighbors failed with them. So a word that the alignment calls missing is taken out when the
# recording as a whole fits the text better without it, by at least GAIN in log-probability; one word at a time, the best first.
GAIN = 2.0
SHORT = 4           # a word of fewer sounds (的, れ, son) is often only swallowed, and takes no room from the others
OTHERS = 1 / 3      # sounds heard in the place of a word that are no other word's, for each of its own, from which on another word was said there
AROUND = 12         # sounds on each side of a word that are weighed with it
MOST = 6            # words taken out of one reading, and candidates looked at each time


def skipped(lp: np.ndarray, ref: Reference, ev, present) -> list[bool] | None:
    """Whether each word of `ref` was read, None when no word was skipped. ev: the evidence of align.score_reference for `ref`
    and `lp`; present: the probability that a word was said, from the deletion evidence of its sounds."""
    from .align import score_reference

    on = [True] * len(ref.words)
    now, score, heard = ref, ev, None
    for _ in range(MOST):
        said = [present([s.llr_del for s in score.slots[slice(*w.phones)]]) for w in now.words]
        gone = {k for k, p in enumerate(said) if p < 0.5}
        if not gone or len(now.words) < 3 or len(gone) > len(ref.words) / 2:      # half of the text: another text, or noise
            break
        if heard is None:
            heard = _onsets(lp)
        ways = []
        for k in gone:
            if now.words[k].phones[1] - now.words[k].phones[0] >= SHORT:
                gain, others = _weigh(lp, now, score, k, heard)
                if gain >= GAIN and others < OTHERS:
                    ways.append((gain, k))
        if not ways:
            break
        out = {max(ways)[1]}
        # a short word beside it that was missing too (over the | lazy) would now find room and pass
        for step in (-1, 1):
            k = (min(out) if step < 0 else max(out)) + step
            while k in gone and now.words[k].phones[1] - now.words[k].phones[0] < SHORT and len(now.words) - len(out) > 2 \
                    and _no_worse(lp, now, score, out, k):
                out.add(k)
                k += step
        place = [i for i, x in enumerate(on) if x]
        for k in out:
            on[place[k]] = False
        now = part(now, [i not in out for i in range(len(now.words))])
        score = score_reference(lp, now)
    return None if all(on) else on


def _around(ref: Reference, ev, a: int, b: int, rows: int) -> tuple[int, int, int, int]:
    """The sounds and the rows around the sounds a to b: what is further away fits the same with them and without them."""
    lo, hi = max(0, a - AROUND), min(len(ref.phones), b + AROUND)
    return lo, hi, 0 if lo == 0 else ev.slots[lo].start_frame, rows if hi == len(ref.phones) else ev.slots[hi - 1].end_frame


def _fit(lp: np.ndarray, ref: Reference, phones: list):
    from .align import score_reference

    return score_reference(lp, replace(ref, phones=phones))


def _weigh(lp: np.ndarray, ref: Reference, ev, k: int, heard: np.ndarray) -> tuple[float, float]:
    """How much better the recording fits the text without word k, in nats, and how many sounds were heard in the place of the
    word that are no other word's, for each of its own. Many: another word was said there, which is no skipped one, and its
    sounds must not fall to the neighbors."""
    a, b = ref.words[k].phones
    lo, hi, t0, t1 = _around(ref, ev, a, b, len(lp))
    if t1 - t0 < 4 or hi - lo == b - a:
        return -np.inf, 0.0
    has, less = _fit(lp[t0:t1], ref, ref.phones[lo:hi]), _fit(lp[t0:t1], ref, ref.phones[lo:a] + ref.phones[b:hi])
    s, e = min(x.start_frame for x in ev.slots[a:b]), max(x.end_frame for x in ev.slots[a:b])
    return less.L_can - has.L_can, float(heard[s:e].sum() - sum(s <= x.start_frame + t0 < e for x in less.slots)) / (b - a)


def _no_worse(lp: np.ndarray, ref: Reference, ev, out: set[int], k: int) -> bool:
    """Whether the recording fits as well when word k, beside the words `out`, is left out with them."""
    w = ref.words
    a, b = w[min(out)].phones[0], w[max(out)].phones[1]
    c, d = min(a, w[k].phones[0]), max(b, w[k].phones[1])
    lo, hi, t0, t1 = _around(ref, ev, c, d, len(lp))
    if t1 - t0 < 4 or hi - lo == d - c:
        return False
    p = ref.phones
    return _fit(lp[t0:t1], ref, p[lo:c] + p[d:hi]).L_can >= _fit(lp[t0:t1], ref, p[lo:a] + p[b:hi]).L_can


def _onsets(lp: np.ndarray) -> np.ndarray:
    """1 at every row in which the speech model begins to hear a sound."""
    from .acoustic import NON_SPEECH

    ids = np.asarray(lp).argmax(-1)
    return (np.concatenate([[True], ids[1:] != ids[:-1]]) & (ids >= NON_SPEECH)).astype(np.int64)


SKIPPED_WORD = 0.02         # such sentences then pass about as often as when the whole text was aligned (1,076 readings with one word left out: 60 %, before 62 %)


def _long_gap(said: Sequence[bool]) -> bool:
    run = most = 0
    for on in said:
        run = 0 if on else run + 1
        most = max(most, run)
    return most >= LEAST_WORDS


def read_part(ref: Reference, heard: Sequence[int]) -> tuple[Reference, list[bool] | None, bool]:
    """The reference with only the words that were read; whether each was, None when no stretch was left out; and whether the
    recording is one of this text, as far as that shows here: of any other text, too, some words fit what was heard."""
    from .text.ipa import to_ids

    symbols = [[i for p in ref.phones[slice(*w.phones)] for i in to_ids(p.ipa)] for w in ref.words]
    said, alike = _search(heard, symbols, [any(c in "0123456789" for c in w.text) for w in ref.words])
    return (part(ref, said), said, alike >= ALIKE) if said else (ref, None, True)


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
    out = replace(ref, words=words, syllables=syllables, phones=phones)
    more = getattr(ref, "word_alternatives", None)
    if more is not None:        # other ways to say a number; not a field, so replace() leaves them behind
        place = {i: k for k, i in enumerate(i for i, on in enumerate(said) if on)}
        out.word_alternatives = {place[i]: v for i, v in more.items() if i in place}
    return out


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
            now = max([words[-1].end] + [x.end for x in words[-1].phones])
            continue
        words.append(WordResult(
            w.text, low, now, now,
            [PhoneResult(x.ipa, low, now, now, dict(NOTHING, p_lenient=low, p_strict=low), score=0.0 if sounds else None) for x in ref.phones[slice(*w.phones)]],
            [SyllableResult(y.text, now, now, tone_expected=y.tone, stress_expected=y.stress, prob=low if characters else None)
             for y in ref.syllables[slice(*w.syllables)]],
            sounds_prob=low, present_prob=0.0, omitted=True, score=0.0 if graded else None))
    share = sum(said) / len(said)
    # the sentence cannot pass on the part that was read; the grades of the reading as a whole count what is missing as nothing
    # (a word or two skipped counts less than a passage: one of ten words leaves 0.68, one of five 0.46; of several
    # each counts more: one in every six words left out does not pass)
    least = 1e-4 if _long_gap(said) else SKIPPED_WORD / max(1, len(said) - sum(said))
    p = min(res.prob, float(np.exp(np.mean([np.log(max(w.prob, least) if not on else max(w.prob, 1e-4)) for w, on in zip(words, said)]))))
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
