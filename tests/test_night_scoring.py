"""Contradictions in a result that testers found: silence that passed, grades of failed words, the tone that was accepted but not asked for."""
import copy

import numpy as np
import pytest

from pronunciada import Scorer


@pytest.fixture(scope="module")
def scorers():
    made = {}

    def get(lang):
        if lang not in made:
            made[lang] = Scorer(lang, threads=2)
        return made[lang]
    return get


@pytest.mark.parametrize("lang, text", [("de", "Mann"), ("de", "ja"), ("en", "a"), ("zh", "啊"), ("ja", "あ")])
@pytest.mark.parametrize("seconds", [1.5, 2, 3, 4])
def test_silence_never_passes(scorers, lang, text, seconds):
    for wav in (np.zeros(int(16000 * seconds), np.float32), np.full(int(16000 * seconds), 1e-6, np.float32)):
        r = scorers(lang).score(wav, text)
        assert r.prob < 0.01 and all(w.omitted for w in r.words)
        assert not any(w.found for w in scorers(lang).timings(wav, text).words)


def test_judge_is_asked_for_the_tone_that_was_heard():
    from pronunciada import judge as J
    from pronunciada.text import get_g2p

    ref = get_g2p("zh")("朋友很好")
    i = next(k for k, s in enumerate(ref.syllables) if s.tone_alts)
    alt = ref.syllables[i].tone_alts[0]
    heard = [{"tone_heard": alt if k == i else s.tone} for k, s in enumerate(ref.syllables)]
    other = J.as_heard(ref, heard)
    assert other.syllables[i].tone == alt and ref.syllables[i].tone != alt and len(other.phones) == len(ref.phones)
    assert J.as_heard(ref, [{"tone_heard": s.tone} for s in ref.syllables]) is None
    wrong = next(t for t in range(1, 5) if t != ref.syllables[i].tone and t not in ref.syllables[i].tone_alts)
    assert J.as_heard(ref, [{"tone_heard": wrong} for _ in ref.syllables[:i + 1]] + [{}] * (len(ref.syllables) - i - 1)) is None or \
        J.as_heard(ref, [{"tone_heard": wrong} for _ in ref.syllables]).syllables[i].tone != wrong
    a = {"word": np.zeros(len(ref.words)), "sound": np.zeros(len(ref.phones)), "tone": np.zeros(len(ref.phones))}
    b = {k: v + 1 for k, v in copy.deepcopy(a).items()}
    J.better(a, b, ref, other)
    k = ref.syllables[i].word
    assert a["word"][k] == 1 and a["word"].sum() == 1 and a["sound"].sum() == ref.words[k].phones[1] - ref.words[k].phones[0]
    J.better(a, {k: v - 5 for k, v in b.items()}, ref, other)
    assert a["word"][k] == 1                                    # only a likelier reading is taken
