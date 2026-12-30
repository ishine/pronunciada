// pronunciada/csrc/pronunciation-unread.h
//
// Copyright (c)  2026  Moglearn

#ifndef PRONUNCIADA_CSRC_PRONUNCIATION_UNREAD_H_
#define PRONUNCIADA_CSRC_PRONUNCIATION_UNREAD_H_

#include <cstdint>
#include <vector>

#include "pronunciada/csrc/pronunciation-scorer.h"
#include "pronunciada/csrc/pronunciation-target.h"

namespace pronunciada {

// A reading that leaves out whole stretches of the text (pronunciada/unread.py).

// Whether each word was read; empty when no long stretch was left out. heard:
// the symbols the speech model heard; words: those of every word of the text;
// numbers: whether each is written with digits (they do not count as words
// that left no trace: the model often hears nothing in a fast number).
std::vector<bool> SaidWords(const std::vector<int32_t> &heard,
                            const std::vector<std::vector<int32_t>> &words,
                            const std::vector<bool> &numbers = {});

// The target with only the words that were said.
Target PartOf(const Target &target, const std::vector<bool> &said);

// The result for PartOf(target, said) as one for `target`.
void PutBack(const Target &target, const std::vector<bool> &said, PronunciationResult *r);

}  // namespace pronunciada

#endif  // PRONUNCIADA_CSRC_PRONUNCIATION_UNREAD_H_
