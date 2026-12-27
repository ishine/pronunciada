# Listening with Ciada and an add-on

Until 1.6.0 Pronunciada listened with a 52 MB copy of [ZIPA](https://github.com/lingjzhu/zipa), which it downloaded at
first use. It now listens with [Ciada](https://github.com/moglearn/ciada), the forced aligner that also gives it the
times of words and sounds, and a 10 MB add-on of its own. Nothing is downloaded after `pip install`.

## How it works

Ciada's speech model (10.2 MB) turns a recording into a row of numbers every 20 ms: how likely each of 127 sound
symbols is, and the values of its inner layers. It was made to place sounds in time, and it is used here exactly as Ciada
ships it, so an update of Ciada does not have to know about Pronunciada.

Placing a sound that is known to be there is easier than telling whether it was said well. Read alone, Ciada's rows miss
too many slightly wrong sounds. The add-on (`pronunciada/data/addon.onnx`, 8.4 million weights stored in 8 bits) reads
those rows and the recording's spectrum and works out what ZIPA would have heard: ZIPA's sound probabilities, and the inner
values that the tone, stress, length and contrast models read.

| | 1.6.0 | now |
|---|---|---|
| speech model | ZIPA in 4 and 8 bits | Ciada, and the add-on |
| size | 52 MB, downloaded | 10.2 MB in Ciada, 10 MB in the package |
| word and sound times | from ZIPA's rows, refined | from Ciada's aligner |
| ONNX Runtime needed | 1.23 | 1.23 |

A recording of more than 20 seconds is heard in windows of 10 seconds with 2 more on each side. That keeps memory down: a
recording of one minute takes 0.9 GB where 1.6.0 took 2.1 GB.

## How it was taught

The add-on was taught to give ZIPA's answers on open recordings: FLEURS, Common Voice, LibriSpeech, Multilingual
LibriSpeech, VoxPopuli, AISHELL-1 and 3, Zeroth-Korean, RuLS and LibriVox, part of them with MUSAN speech, noise or a
room mixed in ([licenses](../docs/LICENSING.md)). ZIPA is the only teacher. The one set of learners among them is the
training half of speechocean762, without its grades. No synthetic voice was used, and Ciada's own weights were not touched.

The second scoring network ([judge.md](judge.md)) reads the add-on's rows, so it was taught again from nothing on them,
with the same kinds of lessons as before: native recordings with their own text and with texts that have one mistake
planted, single words, and the graded learners of speechocean762's training half. It also learned from the answers of the
1.6.0 networks on the same recordings.

## Against 1.6.0

Every benchmark was scored again on 27 December 2026. 1.6.0 was scored on the same recordings, and both versions use the pass line they come with.

Human graders and marked mistakes (higher is better):

| test | measure | 1.6.0 | now |
|---|---|---|---|
| speechocean762, English | sounds, Pearson | 0.698 | 0.744 |
| | words, Pearson | 0.672 | 0.718 |
| | sentence accuracy, Pearson | 0.801 | 0.814 |
| | sentence total, Pearson | 0.815 | 0.825 |
| | sounds, Spearman | 0.502 | 0.500 |
| OMPAL, Mandarin | sentence accuracy, Pearson | 0.696 | 0.707 |
| | wrong characters, ROC AUC | 0.891 | 0.897 |
| L2-ARCTIC, English | marked sounds, ROC AUC | 0.773 | 0.775 |
| EpaDB, English | marked sounds, ROC AUC | 0.754 | 0.753 |

Telling native speakers from learners by the sentence total (ROC AUC):

| test | 1.6.0 | now |
|---|---|---|
| LeaP stories, English (4 native speakers) | 0.866 | 0.747 |
| Speech Accent Archive, English | 0.862 | 0.832 |
| Heroico, Spanish | 0.777 | 0.695 |
| SPLLOC2, Spanish | 0.881 | 0.856 |
| LeaP stories, German | 0.912 | 0.882 |
| L2FOC, French | 0.916 | 0.916 |
| L2FOC, Italian | 0.739 | 0.723 |
| OMPAL, Mandarin | 0.956 | 0.950 |

So the grades are closer to those of teachers, and the total says less about who is a native speaker. The average over six
languages of [learner_benchmark.md](learner_benchmark.md) went from 84.0 to 82.5 %. On the 84 comparisons with Azure
([SCOREBOARD.md](SCOREBOARD.md)) 64 are significant wins (66 in 1.6.0) and none is a significant loss. In English,
recordings that Common Voice's voters accepted or rejected are told apart less well (0.698, 0.749 before).

Native speakers reading the right text: in English 96.5 % of the sentences of the FLEURS test pass, 99.3 % before. This is
a real loss that the practice recordings did not show. On FLEURS validation, where some small settings of both versions were
fitted, 98.2 % pass and 97.7 % did before. The other nine languages are within 0.8 points of 1.6.0 on the test. The 25 languages read by spelling rules are in
[extended_languages.md](extended_languages.md#with-the-add-on).

Speed and size, the first 200 sentences of the speechocean762 test (3.4 seconds on average) on an Apple M3 Pro, audio decoding
included. Three passes each, the two versions in turn, on 27 December 2026; the table has the middle one:

| CPU threads | 1.6.0, median time | now | 1.6.0, times real time | now |
|---:|---:|---:|---:|---:|
| 1 | 73 ms | 69 ms | 45 | 47 |
| 2 | 51 ms | 47 ms | 65 | 70 |
| 4 | 42 ms | 38 ms | 78 | 88 |
| 6 | 41 ms | 36 ms | 80 | 93 |

Peak memory is 0.38 GB (0.40 GB before). The files on disk went from 131 to 106 MB, and Ciada is part of that.

These tests are not fresh. Some of their numbers had been seen during the work, and after that the English sound scores, the
accent model, the scoring networks, the add-on itself, the rule for words that were not said and the pass lines were
changed. Each of those choices was made on practice recordings, none on a test.

The rank order of English sounds was the one number that sent us back after a full count: it stood at 0.476, significantly
behind OpenPronounce's distilled model (0.496). The experts give four sounds in five the full 2, so the order turns on
whether a sound is below 2. A small head for that question now has a share of 0.15 in the grade
(`bench/calib/train_sound_below2.py`), fitted on speechocean762's training half and weighted on 26 of its speakers who were
kept out. The table above has the numbers after that change.

## Against other tools

Of the 163 comparisons with other tools in [learner_benchmark.md](learner_benchmark.md) and
[SCOREBOARD.md](SCOREBOARD.md), 117 are significantly better, 45 have no significant difference and 1 is significantly
worse. The one that is worse: French learners from Hong Kong (L3HK, 126 learners), ranked by how native they sound to
listeners. Concordance is 0.503 against 0.579 for OpenPronounce 1.1.0 (p = 0.004), where 0.5 is chance; 1.6.0 had 0.561. The
74 French learners of the fitting part do not show it (0.536 now, 0.538 in 1.6.0), so there was nothing to choose a remedy
with, and none was fitted on the test.
