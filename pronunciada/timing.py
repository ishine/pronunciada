"""Word and sound times of a recording of a known text, and a playback range for each word.

    res = pronunciada.timings("clip.wav", "The quick brown fox", "en")
    for w in res.words:
        print(w.text, w.start, w.end, w.clip_start, w.clip_end)

The edges come from Ciada (https://ciada.dev), the forced aligner Pronunciada is built on.
Pronunciada reads the text, checks that it was said, and hands Ciada the sounds of each word
(`ciada_edges`).

This is a separate path from scoring and changes no score. The per-sound spans of `score()` are the
one or two frames where the add-on's output peaks; they are right for scoring and are not the
extent of a sound.

Playback ranges (`clip_ranges`): each word's range is its time plus padding; a short word is played
together with a neighboring word. The numbers behind the constants are in results/timings.md.
"""
from __future__ import annotations

import time

import numpy as np

from .types import SoundTiming, TimingResult, WordTiming

SAMPLE_RATE = 16000
JOIN = 0.02               # neighbors closer than this share one edge
MIN_SOUND = 0.005

# Playback ranges. Chosen on the development halves of the hand-labelled sets (results/timings.md).
PADDING = 0.03            # seconds added on each side of a word
MAX_CROSS = 0.0           # with a pause next to the word, how far the range may reach past the pause
SHORT_WORD = 0.12         # a word shorter than this is played with a neighboring word
MAX_GROUP = 3             # at most this many words in one range
MIN_FOUND = 0.5           # below this share of words found, the recording does not fit the text


def _limit_ciada(threads: int) -> None:
    """Hold Ciada to `threads` cores. Its models are shared by the whole process and read the setting
    when they load, so the first limit asked for stays, and a limit the program set itself is kept."""
    from ciada import network, speech

    if speech.THREADS is None and network.THREADS is None:
        speech.THREADS = network.THREADS = int(threads)


def ciada_edges(ref, wav: np.ndarray, skip_words=(), threads: int | None = None):
    """[(start, end) or None] per sound of `ref`, from Ciada. None: the word is in `skip_words`, Ciada
    did not find it (it looks for passages left out in recordings over 30 s), or the text cannot fit."""
    import ciada
    from ciada.aligner import TOO_SHORT
    from ciada.sounds import units

    if threads:
        _limit_ciada(threads)

    out: list = [None] * len(ref.phones)
    skip = set(skip_words)
    parts = []                                       # per word: the sounds that have a symbol Ciada knows
    for wi, w in enumerate(ref.words):
        idx = [i for i in range(*w.phones) if units(ref.phones[i].ipa)]
        if idx and wi not in skip:
            parts.append(idx)
    wav = np.asarray(wav, np.float32)
    if not parts or len(wav) < 0.1 * SAMPLE_RATE or wav.min() == wav.max():      # nothing to line up
        return out
    try:
        got = ciada.align((wav, SAMPLE_RATE), sounds=[[ref.phones[i].ipa for i in idx] for idx in parts])
    except ValueError as e:
        if str(e) != TOO_SHORT:                      # anything else is a fault, not a text that does not fit
            raise
        return out
    for idx, w in zip(parts, got.words):
        for i, s in zip(idx, w.sounds if w.said else ()):
            out[i] = (s.start, max(s.end, s.start + MIN_SOUND))
    found = [i for i, s in enumerate(out) if s]
    for a, b in zip(found, found[1:]):               # a gap this small is not a pause
        if out[a][1] > out[b][0] or 0.0 < out[b][0] - out[a][1] < JOIN:
            c = 0.5 * (out[a][1] + out[b][0])
            out[a], out[b] = (out[a][0], max(out[a][0], c)), (c, max(out[b][1], c))
    return out


# ----------------------------------------------------------------------------- playback ranges

def clip_ranges(words, duration: float, padding: float = PADDING, short_word: float = SHORT_WORD,
                max_cross: float = MAX_CROSS, max_group: int = MAX_GROUP):
    """Playback range of each word. words: [(start, end) or None]; -> [(clip_start, clip_end,
    first word index, last word index) or None].

    The range is the word plus `padding` on each side. Where a pause separates the word from its
    neighbor, the range stays within the pause (it may reach `max_cross` into the neighbor). A word
    shorter than `short_word` is joined with the next word that follows it without a pause, else
    with the one before it, until the group is long enough or has `max_group` words."""
    n = len(words)
    found = [i for i in range(n) if words[i]]
    pos = {i: k for k, i in enumerate(found)}
    out: list = [None] * n

    def joined(a: int, b: int) -> bool:               # no pause between found neighbors a < b
        return words[b][0] - words[a][1] < 1e-6

    for i in found:
        lo = hi = pos[i]
        while words[found[hi]][1] - words[found[lo]][0] < short_word and hi - lo + 1 < max_group:
            if hi + 1 < len(found) and joined(found[hi], found[hi + 1]):
                hi += 1
            elif lo > 0 and joined(found[lo - 1], found[lo]):
                lo -= 1
            else:
                break
        a, b = found[lo], found[hi]
        s, e = words[a][0], words[b][1]
        cs, ce = s - padding, e + padding
        if lo > 0 and not joined(found[lo - 1], a):
            cs = max(cs, words[found[lo - 1]][1] - max_cross)
        if hi + 1 < len(found) and not joined(b, found[hi + 1]):
            ce = min(ce, words[found[hi + 1]][0] + max_cross)
        cs, ce = max(0.0, cs), min(duration, ce)
        out[i] = (cs, max(cs, ce), a, b)
    return out


# ----------------------------------------------------------------------------- public

def _reference(scorer, text):
    from .types import Reference

    if isinstance(text, Reference):
        ref = text
    else:
        from .text import prepare_text

        text = prepare_text(text, scorer.lang)
        if scorer.g2p is None:
            if scorer._g2p_error is not None:
                raise ImportError(str(scorer._g2p_error)) from scorer._g2p_error
            raise ValueError("this Scorer has no text front-end (frontend=False): pass a Reference")
        ref = scorer.g2p(text)
    ref.validate()
    if not ref.phones:
        raise ValueError(f"no sounds in {getattr(ref, 'text', text)!r}")
    return ref


def _said(scorer, wav: np.ndarray, ref, dur: float, warnings: list):
    """The scorer's own checks, on the scorer's own inputs: (fits, [word was said], audio check, [word
    belongs to a stretch that was read]). Same rules as Scorer.score: long stretches of the text that
    were not read are taken out first (pronunciada.unread), the text is too long for the audio, none of
    the text's sounds was heard, and per word the omission model behind WordResult.omitted."""
    from . import features as F
    from . import scorer as S
    from .align import score_reference

    aq = None
    if scorer.audio_check:
        from . import quality as Q

        aq = Q.check(wav, len(ref.syllables), scorer.lang)
    from .audio import SAMPLE_RATE, edge_room, room_for_unsaid

    clip, own = wav, aq
    wav, lead = edge_room(wav)
    lpa, _, emb = scorer._posteriors(wav, {})
    n_words = len(ref.words)
    read, alike = [True] * n_words, True
    if n_words > 1:
        from .mismatch import heard
        from .unread import read_part

        ref, some, alike = read_part(ref, heard(emb.lp if emb else lpa))
        if some:
            read = some
            if not alike:
                warnings.append("the recording does not seem to be of this text")
            if aq is not None:
                own = Q.check(clip, len(ref.syllables), scorer.lang)
        room = room_for_unsaid(len(heard(emb.lp if emb else lpa)), sum(len(p.ipa) for p in ref.phones)) if len(ref.words) > 1 else 0
        if room:                # as Scorer.score does it: room for the words that were not said, or they are laid over the others
            quiet = np.zeros(room, np.float32)
            wav, lead = np.concatenate([quiet, clip, quiet]), room / SAMPLE_RATE
            dur = len(wav) / SAMPLE_RATE
            lpa, _, emb = scorer._posteriors(wav, {})
    ev = score_reference(lpa, ref)
    if not np.isfinite(ev.L_can) or ev.L_can <= -1e5:
        warnings.append("the text is too long for the audio (the expected sounds cannot all fit)")
        return False, [False] * n_words, aq, read
    if scorer.omit_cal and len(ref.words) > 2:
        from .unread import part, read_otherwise, skipped

        on = skipped(lpa, ref, ev, lambda x: S._present_prob(scorer.omit_cal, x), read_otherwise(ref, scorer.lang))
        if on:                  # as in Scorer.score: a word or two skipped
            left = iter(on)
            read = [a and next(left) for a in read]
            ref = part(ref, on)
            ev = score_reference(lpa, ref)
    tab = F.phone_table(lpa, ref, ev, scorer.native, dur)
    silent = len(clip) == 0 or float(np.max(np.abs(clip))) < S.SILENCE_PEAK
    nh = silent or S._not_heard(lpa, tab, len(ref.phones))
    if nh and not silent and scorer._carriers(wav):
        lpa0 = scorer._posteriors(wav, {}, use_carriers=False)[0]
        ev0 = score_reference(lpa0, ref)
        nh = S._not_heard(lpa0, F.phone_table(lpa0, ref, ev0, scorer.native, dur), len(ref.phones))
    if nh and not silent and S._clear_speech(wav, own, len(ref.syllables), scorer.lang):
        nh = False
    if nh:
        warnings.append("none of the text's sounds was heard (noise or silence)")
        if aq is not None:
            aq["issues"] = list(aq["issues"]) + ["not_heard"]
            aq["retry_recommended"] = True
        return False, [False] * n_words, aq, read
    if scorer.omit_cal:
        said = [S._present_prob(scorer.omit_cal, tab["llr_del"][w.phones[0]:w.phones[1]]) >= 0.5
                for w in ref.words]
    else:
        said = [True] * len(ref.words)
    if len(ref.words) > 1:      # a word laid into the silence that was added, or after the last sound that was heard, was not said
        over, end = max(S._over(lpa), S._over(emb.lp) if emb else 0.0), lead + len(clip) / SAMPLE_RATE
        for i, w in enumerate(ref.words):
            at = [(x.start_frame, x.end_frame) for x in ev.slots[w.phones[0]:w.phones[1]] if x.end_frame > x.start_frame]
            if at:
                a, b = (float(scorer.am.frame_to_time(t)) for t in (min(p for p, _ in at), max(q for _, q in at)))
                if len(wav) != len(clip) and (a >= end - 0.03 or b <= lead + 0.03) or a >= over:
                    said[i] = False
    said = iter(said)
    return alike, [on and next(said) for on in read], aq, read


def timings(scorer, audio, text, *, padding: float | None = None, short_word: float | None = None,
            check: bool = True) -> TimingResult:
    """Scorer.timings: see there."""
    from .audio import load_audio
    from .scorer import MIN_AUDIO_S, SILENCE_PEAK, _max_audio_s

    t_all = time.perf_counter()
    timing: dict = {}
    warnings: list[str] = []
    ref = _reference(scorer, text)
    warnings += list(ref.warnings)
    wav = load_audio(audio, max_s=_max_audio_s())
    dur = len(wav) / SAMPLE_RATE
    if dur < MIN_AUDIO_S:
        warnings.append(f"audio is very short ({dur:.2f} s)")
    silent = len(wav) == 0 or float(np.max(np.abs(wav))) < SILENCE_PEAK
    if silent:
        warnings.append("audio is silent")
    n_words = len(ref.words)
    fits, said, aq, read = None, [True] * n_words, None, [True] * n_words
    if check:
        t = time.perf_counter()
        fits, said, aq, read = _said(scorer, wav, ref, dur, warnings)
        timing["check"] = (time.perf_counter() - t) * 1e3
    spans: list = [None] * len(ref.phones)
    if not silent and len(wav) and any(said):
        t = time.perf_counter()
        skip = [i for i, ok in enumerate(said) if not ok]
        spans = ciada_edges(ref, wav, skip, scorer.threads)
        timing["align"] = (time.perf_counter() - t) * 1e3
    words_se: list = []
    for w in ref.words:
        got = [spans[i] for i in range(*w.phones) if spans[i]]
        words_se.append((min(max(got[0][0], 0.0), dur), min(max(got[-1][1], 0.0), dur)) if got else None)
    clips = clip_ranges(words_se, dur, PADDING if padding is None else max(0.0, float(padding)),
                        SHORT_WORD if short_word is None else max(0.0, float(short_word)))
    r = lambda x: round(float(x), 4)                 # noqa: E731
    out = []
    for wi, w in enumerate(ref.words):
        se, cl = words_se[wi], clips[wi]
        sounds = []
        for i in range(*w.phones):
            s = spans[i]
            sounds.append(SoundTiming(ref.phones[i].ipa, None if s is None else r(min(max(s[0], 0.0), dur)),
                                      None if s is None else r(min(max(s[1], 0.0), dur))))
        out.append(WordTiming(text=w.text, found=se is not None,
                              start=None if se is None else r(se[0]), end=None if se is None else r(se[1]),
                              clip_start=None if cl is None else r(cl[0]), clip_end=None if cl is None else r(cl[1]),
                              clip_words=None if cl is None else (cl[2], cl[3]), sounds=sounds))
    share = float(np.mean([w.found for w in out])) if out else 0.0
    if check:
        heard = [w.found for w, on in zip(out, read) if on]      # of a long text, somebody may have read one sentence
        if fits and sum(heard) < MIN_FOUND * len(heard):
            fits = False
            warnings.append(f"{sum(not w.found for w in out)} of {len(out)} words were not heard: "
                            "the recording does not seem to be of this text")
    elif share == 0.0:
        fits = False
    timing["total"] = (time.perf_counter() - t_all) * 1e3
    return TimingResult(lang=scorer.lang, text=ref.text, duration=r(dur), fits=fits, found=share, words=out,
                        warnings=warnings, audio=aq, timing_ms={k: round(v, 3) for k, v in timing.items()})
