# Doubtful words are heard twice

These are the results of version 2.1.0. The changes are listed in the
[changelog](../CHANGELOG.md). The one that matters most here is the answer to
[issue 27](https://github.com/moglearn/pronunciada/issues/27): the score of a word could change a lot when the same recording had a
few milliseconds more or less silence in front.

## What was wrong and what changed

The first word of the recording in the issue scored 13.9 % in one copy and 93.1 % in another that differed by 2 ms of silence. In 216
practice recordings in English, German and Japanese, 1.9 % of the words in full sentences moved by more than 0.3 when the start moved,
and 6.6 % of the words said alone.

A word whose first probability lies between 0.02 and 0.8 is now heard again with the start moved by 13 ms. If the two results
are far apart, it is heard a third time. The score is the average. Words that are clearly right or clearly wrong are heard once.

| the word in the issue, over 40 start points | lowest | highest | below 50 % |
|---|---:|---:|---:|
| 2.0.0 | 9.7 % | 98.6 % | 11 of 40 |
| now | 68.4 % | 98.2 % | 0 of 40 |

## Accuracy

Every benchmark was scored again on 30 December 2026. The outputs of the other systems are the saved ones.

| | 2.0.0 | now |
|---|---:|---:|
| 163 learner comparisons with other systems: better / level / worse | 119 / 44 / 0 | 122 / 41 / 0 |
| 84 comparisons with Azure: ahead / level / behind | 64 / 20 / 0 | 63 / 21 / 0 |
| overall score, six languages | 0.843 | 0.844 |
| English words, Pearson (speechocean762) | 0.716 | 0.724 |
| English sentence accuracy, Pearson (speechocean762) | 0.814 | 0.818 |
| English sentence total, Pearson (speechocean762) | 0.826 | 0.832 |
| German stories, one of the two alone, AUC (LeaP story B) | 0.876 | 0.867 |
| Spanish sentences, native or learner, AUC (Heroico) | 0.735 | 0.730 |

The three comparisons that became significant wins are all English sentence totals, against Azure and both OpenPronounce models. Against Azure,
two rows are no longer significant wins (Spanish and German: naming the word that was swapped for a very different one) and one became a win (Portuguese,
native words flagged).

Native speakers reading the right text, FLEURS test, share of words that pass:

| | en | zh | es | it | ja | ko | fr | de | pt | ru |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.0.0 | 97.3 | 97.1 | 99.2 | 99.0 | 98.0 | 97.3 | 98.7 | 98.1 | 98.5 | 98.3 |
| now | 97.9 | 97.4 | 99.5 | 99.2 | 98.5 | 97.9 | 99.2 | 98.6 | 98.8 | 98.8 |

Chinese and French also gain from numbers that may be said in more than one way.

## Speed

It is slower. A sentence without a doubtful word takes about as long as before, and one with such a word about twice as long. Apple M3 Pro, 30
December 2026, the two versions in turn on a quiet laptop.

The first 200 speechocean762 test sentences (3.4 seconds on average, English learners), three passes, the middle one shown:

| CPU threads | 2.0.0, median | now | 2.0.0, slowest 5 % from | now | 2.0.0, times real time | now |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67 ms | 71 ms | 94 ms | 187 ms | 49 | 37 |
| 2 | 44 ms | 46 ms | 61 ms | 137 ms | 76 | 56 |
| 4 | 35 ms | 38 ms | 47 ms | 99 ms | 94 | 70 |
| 6 | 35 ms | 36 ms | 45 ms | 98 ms | 97 | 73 |

Native speakers, 60 recordings of the FLEURS test per language (9 to 14 seconds each), one thread: 42 times real time in
2.0.0 and 33 times now. A longer recording has more words, so more often one of them is doubtful.

With twelve recordings at a time in six processes, `score_many()` scored the 2,500 speechocean762 test sentences at 224 times real time (`tables/speed_many/2026-12-30.json`), and 2.0.0 right before or after it at 297. On 28 December 2.0.0 had reached 327. With six recordings in three processes it was 161 times, and 214 in 2.0.0.

Memory is about the same: 463 MB at the peak on the English sentences, 444 MB before. `PRONUNCIADA_AGAIN=0` turns the second listen off.
