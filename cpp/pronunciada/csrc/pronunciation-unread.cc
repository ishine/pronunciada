// pronunciada/csrc/pronunciation-unread.cc
//
// Copyright (c)  2026  Moglearn

#include "pronunciada/csrc/pronunciation-unread.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>

namespace pronunciada {

namespace {

constexpr int32_t kLeastWords = 3, kLeastSounds = 12;
// prices, in hundredths
constexpr int32_t kSame = 100, kOther = -100, kGap = -70;
constexpr int32_t kLeap = -500, kFar = -2, kFirst = 100, kLast = 300;
constexpr double kFilled = 0.5;
constexpr int32_t kRun = 3;
constexpr double kNotSaid = 1e-4;

// A step of the best way: a heard symbol that is the text's, another heard
// one, or a symbol of the text only.
enum class Step : uint8_t { kTextOnly, kOtherHeard, kSameHeard };

// The heard symbols from here to the next kRun in a row that are those of the
// text.
template <typename Iterator>
int32_t Others(Iterator from, Iterator to) {
  int32_t count = 0, run = 0;
  for (; from != to; ++from) {
    count += *from != Step::kTextOnly;
    run = *from == Step::kSameHeard ? run + 1 : 0;
    if (run == kRun) return count - kRun;
  }
  return count;
}

}  // namespace

std::vector<bool> SaidWords(const std::vector<int32_t> &heard,
                            const std::vector<std::vector<int32_t>> &words,
                            const std::vector<bool> &numbers) {
  std::vector<int32_t> text;
  std::vector<int32_t> ends = {0};  // the symbols at which a word begins, and the end of the text
  for (const std::vector<int32_t> &w : words) {
    text.insert(text.end(), w.begin(), w.end());
    ends.push_back(static_cast<int32_t>(text.size()));
  }
  const int32_t n = static_cast<int32_t>(text.size());
  const int32_t m = static_cast<int32_t>(heard.size());
  const int32_t num_words = static_cast<int32_t>(words.size());
  if (num_words <= kLeastWords || m == 0) return {};
  std::vector<int32_t> rows((static_cast<size_t>(m) + 1) * (n + 1));
  auto at = [&](int32_t i, int32_t j) -> int32_t & {
    return rows[static_cast<size_t>(i) * (n + 1) + j];
  };
  // a leap from the beginning of word a to that of word b (b = num_words: the end)
  auto leap = [&](int32_t i, int32_t a, int32_t b) {
    return at(i, ends[a]) + (a == 0 ? kFirst : 0) + (b == num_words ? kLast : 0) + kLeap +
           kFar * (ends[b] - ends[a]);
  };
  // goes on in the text without the recording
  auto along = [&](int32_t i) {
    for (int32_t j = 1; j <= n; ++j) at(i, j) = std::max(at(i, j), at(i, j - 1) + kGap);
    // the best word to leap from, by the values before any leap
    int32_t top = at(i, 0) + kFirst;
    for (int32_t b = 1; b <= num_words; ++b) {
      int32_t &x = at(i, ends[b]);
      const int32_t here = x - kFar * ends[b];
      x = std::max(x, top + kFar * ends[b] + kLeap + (b == num_words ? kLast : 0));
      top = std::max(top, here);
    }
    for (int32_t j = 1; j <= n; ++j) at(i, j) = std::max(at(i, j), at(i, j - 1) + kGap);
  };
  std::fill(rows.begin(), rows.begin() + n + 1, -1000000000);
  at(0, 0) = 0;
  along(0);
  for (int32_t i = 1; i <= m; ++i) {
    at(i, 0) = at(i - 1, 0) + kGap;
    for (int32_t j = 1; j <= n; ++j) {
      at(i, j) = std::max(at(i - 1, j) + kGap,
                          at(i - 1, j - 1) + (text[j - 1] == heard[i - 1] ? kSame : kOther));
    }
    along(i);
  }
  // the way back: the leaps of the best way, and its steps between them
  struct Leap {
    int32_t from, to;
    size_t step;
  };
  std::vector<Leap> leaps;
  std::vector<Step> steps;
  int32_t i = m, j = n;
  while (i > 0 || j > 0) {
    const int32_t v = at(i, j);
    const bool same = i && j && text[j - 1] == heard[i - 1];
    if (i && j && v == at(i - 1, j - 1) + (same ? kSame : kOther)) {
      steps.push_back(same ? Step::kSameHeard : Step::kOtherHeard);
      --i;
      --j;
    } else if (i && v == at(i - 1, j) + kGap) {
      steps.push_back(Step::kOtherHeard);
      --i;
    } else if (j && v == at(i, j - 1) + kGap) {
      steps.push_back(Step::kTextOnly);
      --j;
    } else {
      int32_t b = static_cast<int32_t>(std::lower_bound(ends.begin(), ends.end(), j) - ends.begin());
      int32_t a = b - 1;
      while (a > 0 && leap(i, a, b) != v) --a;
      j = ends[a];
      leaps.push_back({a, b, steps.size()});
    }
  }
  std::vector<bool> said(num_words, true);
  for (const Leap &x : leaps) {
    const int32_t sounds = ends[x.to] - ends[x.from];
    int32_t sure_words = 0, sure_sounds = 0;
    for (int32_t k = x.from; k != x.to; ++k) {
      if (!numbers.empty() && numbers[k]) continue;
      ++sure_words;
      sure_sounds += ends[k + 1] - ends[k];
    }
    if (sure_words < kLeastWords || sure_sounds < kLeastSounds) continue;
    const auto here = steps.begin() + x.step;
    if (Others(here, steps.end()) + Others(std::make_reverse_iterator(here), steps.rend()) <
        kFilled * sounds) {
      std::fill(said.begin() + x.from, said.begin() + x.to, false);
    }
  }
  const auto read = std::count(said.begin(), said.end(), true);
  if (read == 0 || read == num_words) return {};
  return said;
}

Target PartOf(const Target &target, const std::vector<bool> &said) {
  Target t;
  t.lang = target.lang;
  t.text = target.text;
  t.warnings = target.warnings;
  for (size_t k = 0; k != target.words.size(); ++k) {
    if (!said[k]) continue;
    TargetWord w = target.words[k];
    const int32_t word = static_cast<int32_t>(t.words.size());
    const int32_t s0 = w.first_syllable - static_cast<int32_t>(t.syllables.size());
    const int32_t p0 = w.first_sound - static_cast<int32_t>(t.sounds.size());
    for (int32_t i = w.first_syllable; i != w.end_syllable; ++i) {
      TargetSyllable y = target.syllables[i];
      y.word = word;
      y.first_sound -= p0;
      y.end_sound -= p0;
      t.syllables.push_back(std::move(y));
    }
    for (int32_t i = w.first_sound; i != w.end_sound; ++i) {
      TargetSound x = target.sounds[i];
      x.word = word;
      x.syllable -= s0;
      t.sounds.push_back(std::move(x));
    }
    w.first_syllable -= s0;
    w.end_syllable -= s0;
    w.first_sound -= p0;
    w.end_sound -= p0;
    t.words.push_back(std::move(w));
  }
  return t;
}

void PutBack(const Target &target, const std::vector<bool> &said, PronunciationResult *r) {
  auto has = [](const auto &all, auto value) {
    return std::any_of(all.begin(), all.end(), [&](const auto &x) { return value(x) >= 0; });
  };
  const bool graded = has(r->words, [](const WordScore &w) { return w.score; });
  const bool sound_grades = has(r->sounds, [](const SoundScore &x) { return x.score; });
  const bool characters = has(r->syllables, [](const SyllableScore &y) { return y.prob; });
  std::vector<WordScore> words;
  std::vector<SyllableScore> syllables;
  std::vector<SoundScore> sounds;
  double now = 0, sum = 0;
  size_t next = 0;
  // a word or two skipped counts less than a passage
  int32_t run = 0, longest = 0;
  for (bool on : said) {
    run = on ? 0 : run + 1;
    longest = std::max(longest, run);
  }
  const double least = longest >= kLeastWords ? kNotSaid : 0.02 / std::max<int64_t>(1, std::count(said.begin(), said.end(), false));
  for (size_t k = 0; k != target.words.size(); ++k) {
    const TargetWord &tw = target.words[k];
    WordScore w;
    if (said[k]) {
      w = r->words[next++];
      now = w.end;
      for (int32_t i = 0; i != w.num_sounds; ++i) {
        now = std::max<double>(now, r->sounds[w.first_sound + i].end);
      }
      const int32_t p0 = w.first_sound - tw.first_sound;
      for (int32_t i = 0; i != w.num_syllables; ++i) {
        SyllableScore y = r->syllables[w.first_syllable + i];
        y.first_sound -= p0;
        syllables.push_back(std::move(y));
      }
      for (int32_t i = 0; i != w.num_sounds; ++i) sounds.push_back(r->sounds[w.first_sound + i]);
    } else {
      w.text = tw.text;
      w.prob = w.sounds_prob = kNotSaid;
      w.omitted = true;
      w.start = w.end = now;
      if (graded) w.score = 0;
      w.num_syllables = tw.end_syllable - tw.first_syllable;
      w.num_sounds = tw.end_sound - tw.first_sound;
      for (int32_t i = tw.first_syllable; i != tw.end_syllable; ++i) {
        const TargetSyllable &ty = target.syllables[i];
        SyllableScore y;
        y.text = ty.text;
        y.first_sound = ty.first_sound;
        y.num_sounds = ty.end_sound - ty.first_sound;
        y.start = y.end = now;
        y.tone_expected = ty.tone;
        y.stress_expected = ty.stress;
        if (characters) y.prob = kNotSaid;
        syllables.push_back(std::move(y));
      }
      for (int32_t i = tw.first_sound; i != tw.end_sound; ++i) {
        SoundScore x;
        x.ipa = target.sounds[i].ipa;
        x.prob = x.prob_lenient = x.prob_strict = kNotSaid;
        x.start = x.end = now;
        if (sound_grades) x.score = 0;
        sounds.push_back(std::move(x));
      }
    }
    w.first_syllable = tw.first_syllable;
    w.first_sound = tw.first_sound;
    sum += std::log(std::max(w.prob, said[k] ? kNotSaid : least));
    words.push_back(std::move(w));
  }
  const double share = static_cast<double>(next) / static_cast<double>(words.size());
  // the sentence cannot pass on the part that was read; the grades of the
  // reading as a whole count what is missing as nothing
  r->prob = std::min(r->prob, std::exp(sum / static_cast<double>(words.size())));
  r->completeness *= share;
  if (r->accuracy >= 0) r->accuracy *= share;
  if (r->total >= 0) r->total *= share;
  r->words = std::move(words);
  r->syllables = std::move(syllables);
  r->sounds = std::move(sounds);
}

}  // namespace pronunciada
