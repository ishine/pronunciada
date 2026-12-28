"""The judge: a small network that takes a second look at every expected sound.

The calibrators of `scorer.py` work from one row of evidence per sound. The judge also reads the
speech model's 20 ms rows around the sound (three inner layers, the sound probabilities, pitch and
loudness), so it sees how a sound was said and not only which symbol won. It was trained on native
recordings with the right text and with texts where one sound, tone, stress or word is wrong, on
single words, and on rated learners. Two networks trained apart are averaged in each file,
all in data/judge. English and Mandarin read files of their own, the added languages share seven
(FILES), and judge.onnx is for the rest. A prompt of one word in the first ten languages, Mandarin
aside, reads single.onnx.

Every recording is judged twice, from the rows of the add-on and from those of the second opinion
(acoustic.py), which has the same set of files in data/judge/second. The two are averaged.

The probabilities of words, sounds and Mandarin tones are a mean of the calibrators' and the
judge's in log-odds in which the judge has three parts of five (WEIGHT), nine of ten in the added
languages. The 0-1 grades of sentences in English and Mandarin, and of sounds and words in English,
are averaged with it too (GRADES, PART_GRADES). The two make different mistakes, and the mean beats both.
PRONUNCIADA_JUDGE=0 turns it off.
"""
from __future__ import annotations

import functools
import math
import os
from importlib import resources

import numpy as np

from .ahead import Ahead

WEIGHT = 0.6
# Languages with a network of their own: the same network, taught on with more native speech of the language
# (results/extended_languages.md). It counts for more, because the calibrators know nothing about these languages.
OWN = {**dict.fromkeys(("ar", "da", "he", "ro", "vi"), "added.onnx"),
       **dict.fromkeys(("fi", "hu", "id", "ms"), "added2.onnx"),
       **dict.fromkeys(("pl", "el"), "added3.onnx"),
       **dict.fromkeys(("cs", "sk", "uk", "bg"), "added4.onnx"),
       **dict.fromkeys(("nl", "hi", "th", "fil"), "added5.onnx"),
       **dict.fromkeys(("ca", "hr", "tr"), "added6.onnx"),
       **dict.fromkeys(("nb", "sv"), "added7.onnx")}
OWN_WEIGHT = 0.9
# English and Mandarin have one too: judge.onnx taught on with more native speech of the language and with its rated
# learners. These two keep the usual weight.
FILES = {**OWN, "en": "english.onnx", "zh": "mandarin.onnx"}
# A prompt of one word has a network of its own, the same one taught on with single words only: real one-word
# recordings, words cut out of sentences, and learners' words with their experts' grades (results/judge.md, One word).
SINGLE = dict.fromkeys(("en", "de", "es", "fr", "it", "pt", "ru", "ja", "ko"), 0.7)
# The judge has not been taught what a word left out looks like. So the log-odds of the word go down by ABSENT[0] times
# what the log-odds that it was said at all (WordResult.present_prob) fall short of ABSENT[1]. Set on practice sentences
# with a word put into the text that was not said: 80 % of those words fail instead of 69 %, as many right ones as before.
ABSENT = (2.0, 1.0)
# languages with a network of their own that needs nothing taken off
_OWN_LINE = ("ar", "bg", "ca", "cs", "el", "fi", "fil", "he", "hi", "hr", "hu", "id", "ms", "nb", "nl", "pl", "ro", "sk", "sv",
             "th", "tr", "uk", "vi")
# taken off it for every word and every sound, so that about as many right ones fall under 0.5 as did before the
# judge (words 1 in 80, sounds 1 in 350). Core: set on native recordings of the ten languages and on rated learners of
# English, all kept out of the judge's training. For 1.6.0 the word line of the ten was set again, to flag as many right
# native words as 1.5.0 did (results/judge.md). The languages read by spelling rules: set on their dev recordings.
STRICTER = {"word": {"core": 2.3, "en": 3.7, "zh": 2.0, "es": 2.15, "fr": 2.1, "de": 2.7, "it": 2.55, "pt": 2.15, "ru": 1.55,
                     "ko": 1.45, "extended": 1.0, "sw": 0.5,
                     **dict.fromkeys(_OWN_LINE, 0.0), "da": -0.5, "fi": 0.5, "id": 0.6, "nl": 0.6, "nb": 0.5, "ar": 0.3,
                     "bg": 0.3, "hr": 0.3, "uk": 0.3, "ro": 0.3, "hu": 0.3, "hi": 0.3, "pl": -0.4, "el": -0.6, "th": -0.3},
            "sound": {"core": 1.9, "en": 2.7, "fr": 1.5, "de": 2.3, "es": 2.0, "zh": 2.1, "extended": 1.5, "da": 0.0, **dict.fromkeys(_OWN_LINE, 0.0)},
            "tone": {"core": 3.5, "extended": 3.5}}       # Mandarin (results/judge.md, Tones)
# the same for a prompt of one word, set on single recorded words in six languages (Common Voice)
ONE_WORD = -0.75
# with the network for single words: about as many right words fail as before (1.6.0 and after) on kept-out recordings of each
# language; Italian and Korean have too few and lean on the middle of the others
SINGLE_ONE_WORD = {"en": -1.4, "de": -1.0, "es": -0.85, "fr": -0.35, "pt": -0.7, "ru": -0.5, "ja": 0.3, "it": -0.7, "ko": -0.9}
# languages with a network of their own: as many right words fail as before on 1,151 recorded words in eleven of them
# (Common Voice)
OWN_ONE_WORD = -3.6
# inner layers, and the size each is divided by to bring them to a common range
LAYERS = (("enc0", 1.05), ("enc1", 0.62), ("enc5", 0.094))
COLUMNS = ("llr_sub", "llr_del", "n_frames", "peak_post", "llr_sub_per_frame", "can_mean", "can_max", "comp_mean",
           "comp_max", "log_ratio_comp", "ent_nonblank", "blank_mean", "comp_dist", "last_can_mean", "last_can_max",
           "last_log_ratio_comp", "stress", "is_nucleus", "alt_index", "gap_before", "gap_after", "word_start",
           "word_end")
LENGTH = {"long": 2, "short": 1}


def enabled() -> bool:
    from .contrast_heads import permissive

    if permissive():                  # trained on references from the share-alike lexicons (docs/LICENSING.md)
        return False
    return os.environ.get("PRONUNCIADA_JUDGE", "1").strip().lower() not in ("0", "off", "false", "no")


def network(lang: str, words: int = 2, second: bool = False) -> str:
    """The file in data/judge that judges a prompt of so many words in a language. The networks that read
    the second opinion are in a folder of their own."""
    if words == 1 and lang in SINGLE:
        name = "single.onnx"
    else:
        name = FILES.get(lang, "judge.onnx")
    return "second/" + name if second else name


def weight(lang: str, words: int = 2) -> float:
    if words == 1 and lang in SINGLE:
        return SINGLE[lang]
    return OWN_WEIGHT if lang in OWN else WEIGHT


@functools.lru_cache(maxsize=8)
def session(threads: int = 1, name: str = "judge.onnx"):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    folder = os.environ.get("PRONUNCIADA_JUDGES")               # other networks, for experiments
    data = (open(f"{folder}/{name}", "rb").read() if folder and os.path.exists(f"{folder}/{name}")
            else resources.files("pronunciada").joinpath(f"data/judge/{name}").read_bytes())
    return ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])


def pitch_rows(track, rows: int) -> np.ndarray:
    """[rows, 14] pitch, voicing and loudness at the two 10 ms steps of each 20 ms row."""
    from .prosody import features as PF

    f = PF.frame_features(track)
    f = np.concatenate([f, PF.register_features(f)], 1)
    j = np.clip(2 * np.arange(rows) + 3, 0, max(0, len(f) - 2))
    f = np.concatenate([f[j], f[j + 1]], 1)
    return np.clip(f, -5.08, 5.08).astype(np.float32)


def inputs(lp: np.ndarray, emb: dict, track, ref, dur: float) -> dict:
    """The network's inputs for one recording and one text. lp: the speech model's own log
    probabilities (before the language adapter)."""
    from . import features as F
    from .align import score_reference
    from .text.ipa import to_ids

    lp = np.asarray(lp, np.float32)
    rows, n = len(lp), len(ref.phones)
    ev = score_reference(lp, ref)
    table = F.phone_rows(lp, ref, ev, None, dur)
    start = np.array([q.start_frame for q in ev.slots])
    end = np.array([q.end_frame for q in ev.slots])
    first = {w.phones[0] for w in ref.words}
    last = {w.phones[1] - 1 for w in ref.words}
    x = np.full((n, len(COLUMNS)), np.nan, np.float32)
    symbols = np.zeros((n, lp.shape[1]), np.float32)
    asked = np.zeros((n, 4), np.int64)
    words = np.zeros((len(ref.words), n), np.float32)
    for i, r in enumerate(table):
        r["gap_before"] = start[i] - (end[i - 1] if i else 0)
        r["gap_after"] = (start[i + 1] if i + 1 < n else rows) - end[i]
        r["word_start"], r["word_end"] = i in first, i in last
        x[i] = [np.nan if r.get(k) is None else float(r[k]) for k in COLUMNS]
        p = ref.phones[i]
        q = ref.syllables[p.syllable]
        symbols[i, to_ids(p.ipa)] = 1
        asked[i] = q.tone or 0, 3 if q.stress is None else q.stress, LENGTH.get(p.length, 0), p.is_nucleus
        words[p.word, i] = 1
    signed = np.nan_to_num(np.sign(x) * np.log1p(np.abs(x)), nan=0.0, posinf=0.0, neginf=0.0)
    clip = np.array([math.log(dur), n / dur, math.log(n), start[0] * 0.02,
                     (np.maximum(0, start[1:] - end[:-1]).sum() * 0.02 if n > 1 else 0) / dur], np.float32)
    s = np.minimum(start, rows - 1).clip(0)
    return {
        "enc": np.clip(np.concatenate([emb[k] / v for k, v in LAYERS], 1), -3.97, 3.97).astype(np.float32),
        "lp": 1.5 + np.maximum(lp, -21.25) / 3,
        "pitch": pitch_rows(track, rows),
        "evidence": np.concatenate([signed, np.isnan(x)], 1).astype(np.float32),
        "symbols": symbols, "asked": asked, "start": s.astype(np.int64),
        "end": np.maximum(np.minimum(end, rows), s + 1).astype(np.int64), "words": words, "clip": clip}


# A sentence passes when its own log-odds and those of its average sound add up to more than this. Set on Common Voice
# practice clips: as many good recordings pass as before (results/judge.md, Sentences).
SENTENCE_LINE = 2.8
def sentence(prob: float, sounds, tones=(), less: float = 0.0) -> float:
    """Sentence probability of two or more words: the log-odds of the sentence heads and of the average sound, added.
    The heads were trained on whole sentences and hardly notice one wrong word. In Mandarin the tones count as sounds,
    without the strictness `less` that mix() took off them."""
    sounds = [x for x in sounds if x is not None]
    sounds += [float(mix(t, math.log(t / (1 - t)), less)) for t in tones if t is not None and 0 < t < 1]
    if not sounds:
        return float(prob)
    z = -SENTENCE_LINE
    for p in (float(prob), float(np.mean(sounds))):
        p = min(max(p, 1e-4), 1 - 1e-4)
        z += math.log(p / (1 - p))
    return min(max(1 / (1 + math.exp(-z)), 1e-4), 1 - 1e-4)


def said(prob: float, present: float | None) -> float:
    """The probability of a word that may not have been said at all (see ABSENT)."""
    if present is None:
        return float(prob)
    p, q = (min(max(float(x), 1e-6), 1 - 1e-6) for x in (prob, present))
    z = math.log(p / (1 - p)) + ABSENT[0] * min(math.log(q / (1 - q)) - ABSENT[1], 0.0)
    return 1 / (1 + math.exp(-z))


def stricter(kind: str, lang: str, tier: str, words: int = 2) -> float:
    if kind == "word" and words == 1:
        return OWN_ONE_WORD if lang in OWN else SINGLE_ONE_WORD.get(lang, ONE_WORD)
    t = STRICTER[kind]
    return t.get(lang, t[tier])


def judge(lp, emb: dict, track, ref, dur: float, threads: int = 1) -> dict | None:
    """word, sound, tone: log-odds that each word, sound, and the tone on each vowel was said right.
    The grades are on the judge's own scales (see GRADES). None when there is nothing to judge."""
    if not ref.phones or len(lp) < 2 or any(k not in emb for k, _ in LAYERS):
        return None
    heard = [(lp, emb, False)]
    if "second.lp" in emb:
        heard.append((emb["second.lp"], {k: emb["second." + k] for k, _ in LAYERS}, True))

    def opinion(q, layers, second):
        sound, word, sentence = session(threads, network(ref.lang, len(ref.words), second)).run(
            None, inputs(q, layers, track, ref, dur))
        return {"word": -word[:, 1].astype(np.float64), "sound": -sound[:, 3].astype(np.float64),
                "tone": -sound[:, 4].astype(np.float64), "sentence": sentence.astype(np.float64)}

    others = [Ahead(lambda h=h: opinion(*h), start=threads > 1) for h in heard[1:]]
    out = [opinion(*heard[0])] + [o() for o in others]
    judged = {k: np.mean([o[k] for o in out], 0) for k in out[0]}
    judged["each"] = out
    return judged


def mix(prob, judged, shift=0.0, weight: float = WEIGHT):
    """The calibrators' probability and the judge's log-odds (moved by `shift` for a strictness other
    than the usual), averaged in log-odds. Numbers or arrays."""
    p = np.clip(np.asarray(prob, np.float64), 1e-5, 1 - 1e-5)
    j = np.clip(np.asarray(judged, np.float64), -11.5, 11.5) + shift
    return 1 / (1 + np.exp(-((1 - weight) * np.log(p / (1 - p)) + weight * j)))


# Sentence grades (0-1): mean and spread of the released grade and of the judge's on the same training speakers,
# who were kept out of the judge's own training. Only the two languages with human grades to learn from.
GRADES = {
    "en": {"accuracy": (0, 0.770, 0.174, 0.247, 1.480), "fluency": (1, 0.785, 0.158, 0.324, 1.411),
           "prosodic": (2, 0.753, 0.150, 0.041, 1.334), "total": (3, 0.726, 0.173, -0.169, 1.499)},
    "zh": {"accuracy": (4, 0.783, 0.102, 0.762, 0.919), "fluency": (1, 0.734, 0.092, 0.668, 0.784),
           "prosodic": (2, 0.751, 0.070, 0.533, 0.766)}}
# the judge's share; in Mandarin it is much the better of the two on the kept-out speakers (accuracy .76 against .61)
GRADE_WEIGHT = {"en": 0.5, "zh": 0.75}
# The 0-1 grades of words and sounds in a sentence, same share: the judge's probability, with its log-odds lowered by the third
# number, times the first plus the second, a straight line to the experts' grades, fitted on the same kept-out speakers.
PART_GRADES = {"en": {"word": (0.617, 0.373, 3.25), "sound": (0.758, 0.223, 2.5)}}
# the experts give four sounds in five the full 2, so what puts sounds in the right order is mostly whether one is below 2.
# The English sound model has a head for that question (lt2), and it joins the grade of the sound with this weight.
FULL_WEIGHT = {"en": 0.15}


def grade(released, judged, kind: str, lang: str):
    """The released 0-1 grade and the judge's, averaged after the judge's is brought to the same scale."""
    _, m, sd, mj, sj = GRADES[lang][kind]
    w = GRADE_WEIGHT[lang]
    return np.clip((1 - w) * np.asarray(released, np.float64)
                   + w * (m + sd * (np.asarray(judged, np.float64) - mj) / sj), 0.0, 1.0)


def part_grades(released, judged, kind: str, lang: str):
    """The released 0-1 grades of the words or sounds of a sentence, averaged with the judge's. Unchanged in a
    language without human grades to learn from."""
    if lang not in PART_GRADES:
        return released
    a, b, less = PART_GRADES[lang][kind]
    w = GRADE_WEIGHT[lang]
    p = 1 / (1 + np.exp(-np.clip(np.asarray(judged, np.float64) - less, -30.0, 30.0)))
    return np.clip((1 - w) * np.asarray(released, np.float64) + w * (a * p + b), 0.0, 1.0)


def sentence_grades(scores: dict, judged, lang: str) -> dict:
    out = dict(scores)
    for k in ("accuracy", "fluency", "prosodic", "total"):
        if k in GRADES.get(lang, ()) and out.get(k) is not None:
            out[k] = float(grade(out[k], judged[GRADES[lang][k][0]], k, lang))
    return out


def character(tone: float, sounds) -> float:
    """Log-odds that a Mandarin character was right: its tone and all of its sounds."""
    p = 1 / (1 + math.exp(-min(max(tone, -30.0), 30.0)))
    if len(sounds):
        p *= 1 / (1 + math.exp(-min(max(float(np.min(sounds)), -30.0), 30.0)))
    p = min(max(p, 1e-5), 1 - 1e-5)
    return math.log(p / (1 - p))
