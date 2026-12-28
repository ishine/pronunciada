# Listening with Ciada and an add-on

Until 1.6.0 Pronunciada listened with a 52 MB copy of [ZIPA](https://github.com/lingjzhu/zipa). It now listens with
[Ciada](https://github.com/moglearn/ciada), the forced aligner that also gives it the times of words and sounds, and an
add-on of its own.

## How it works

Ciada's speech model (10 MB) turns a recording into a row of numbers every 20 ms: how likely each of 127 sound
symbols is, and the values of its inner layers. It was made to place sounds in time, and it is used here exactly as Ciada
ships it, so an update of Ciada does not have to know about Pronunciada.

Placing a sound that is known to be there is easier than telling whether it was said well. Read alone, Ciada's rows miss
too many slightly wrong sounds. The add-on is one network of 20 MB that goes on from them. Ciada's speech model was cut
down from the first layers of ZIPA, so the add-on is made from the later layers of the same model: a small network
corrects Ciada's rows, and a cut-down copy of those layers does the rest.

| | 1.6.0 | now |
|---|---|---|
| speech model | ZIPA in 4 and 8 bits | Ciada and the add-on |
| size | 52 MB | 10 MB in Ciada and 20 MB |
| word and sound times | from ZIPA's rows, refined | from Ciada's aligner |
| ONNX Runtime needed | 1.23 | 1.23 |

The add-on comes with the package. Nothing is downloaded at run time.

A recording of more than 20 seconds is heard in windows of 10 seconds with 2 more on each side. That keeps memory down: a
recording of one minute takes 1.1 GB where 1.6.0 took 2.0 GB.

## How it was made

Those later layers hold 45 MB at 4 and 8 bits, more than the rest of the package together. Leaving out whole layers lost
less than making every layer narrower: 10 of the 12 layers stay, each with the busier half of its feed-forward units. The cut network was then taught to give the whole model's
answers, in its sound probabilities and in every layer that the scoring models read, with its weights rounded to 4 bits
while it learned. The lessons were open
recordings: FLEURS, Common Voice, LibriSpeech, Multilingual LibriSpeech, VoxPopuli, AISHELL-1 and 3, Zeroth-Korean, RuLS
and LibriVox, part of them with MUSAN speech, noise or a room mixed in ([licenses](../docs/LICENSING.md)). ZIPA is the only
teacher. The one set of learners among them is the training half of speechocean762, without its grades. No synthetic
voice was used, and Ciada's own weights were not touched.

The models that turn those rows into scores read other numbers than before, so the scoring networks ([judge.md](judge.md)),
the accent model and the pass lines were fitted again. Each scoring network started from the one of 1.6.0 and saw the same
kind of lessons: right readings, the same recordings with sounds or words of the text changed, and learners with their
experts' grades. Two passes over them were too few. With six to ten passes the main network found 88.5 % of the slightly
wrong words on practice recordings (87.2 % with two), with as many right words failed as
in the last version on the 52 MB model, which found 85.9 %.

## Against 1.6.0

Every benchmark was scored again on 28 December 2026. 1.6.0 was scored on the same recordings, and both versions use the
pass line they come with.

Human graders and marked mistakes (higher is better):

| test | measure | 1.6.0 | now |
|---|---|---|---|
| speechocean762, English | sounds, Pearson | 0.698 | 0.741 |
| | sounds, Spearman | 0.502 | 0.498 |
| | words, Pearson | 0.672 | 0.716 |
| | sentence accuracy, Pearson | 0.801 | 0.814 |
| | sentence total, Pearson | 0.815 | 0.826 |
| OMPAL, Mandarin | sentence accuracy, Pearson | 0.696 | 0.717 |
| | wrong characters, ROC AUC | 0.891 | 0.902 |
| L2-ARCTIC, English | marked sounds, ROC AUC | 0.773 | 0.753 |
| EpaDB, English | marked sounds, ROC AUC | 0.754 | 0.747 |
| L3HK, listeners' ratings | French, concordance | 0.561 | 0.562 |
| | German, concordance | 0.531 | 0.595 |
| | Spanish, concordance | 0.492 | 0.570 |

Telling native speakers from learners by the sentence total (ROC AUC):

| test | 1.6.0 | now |
|---|---|---|
| LeaP stories, English (4 native speakers) | 0.866 | 0.774 |
| Speech Accent Archive, English | 0.862 | 0.866 |
| Heroico, Spanish | 0.777 | 0.735 |
| SPLLOC2, Spanish | 0.881 | 0.889 |
| LeaP stories, German | 0.912 | 0.937 |
| L2FOC, French | 0.916 | 0.899 |
| L2FOC, Italian | 0.739 | 0.748 |
| OMPAL, Mandarin | 0.956 | 0.964 |

The average over six languages of [learner_benchmark.md](learner_benchmark.md) went from 84.0 to 84.3 %. What got worse is
the marked sounds of L2-ARCTIC and EpaDB, and telling native speakers from learners in LeaP's English stories and in
Heroico. On the 84 comparisons with Azure ([SCOREBOARD.md](SCOREBOARD.md)) 64 are significant wins (66 in 1.6.0) and none
is a significant loss. In English, recordings that Common Voice's voters accepted or rejected are told apart a little less
well (0.739, 0.749 before).

Native speakers reading the right text: in English 98.8 % of the sentences of the FLEURS test pass, 99.3 % before. The other
nine languages are within 0.5 points of 1.6.0. The 25 languages read by spelling rules are in
[extended_languages.md](extended_languages.md#with-the-add-on). Catalan, Polish and Bulgarian catch fewer of the slightly wrong words
than before.

Speed and size, the first 200 sentences of the speechocean762 test (3.4 seconds on average) on an Apple M3 Pro, audio decoding
included. Three passes each, the two versions in turn, on 28 December 2026; the table has the middle one:

| CPU threads | 1.6.0, median time | now | 1.6.0, times real time | now |
|---:|---:|---:|---:|---:|
| 1 | 75 ms | 66 ms | 44 | 49 |
| 2 | 52 ms | 44 ms | 63 | 76 |
| 4 | 44 ms | 35 ms | 75 | 93 |
| 6 | 44 ms | 34 ms | 75 | 97 |

With many recordings at once it is 327 times real time ([speed_2026-12-28.md](speed_2026-12-28.md)). Peak memory is 0.45 GB (0.38 GB before). The files on disk went from 129 to 114 MB, and that includes Ciada.

These tests are not fresh. Most of them had been scored several times during the work, and the scoring networks, the accent
model and the pass lines were changed in between. Each of those choices was made on practice recordings, none on a test. The
last change, teaching the main scoring network longer, was chosen on practice recordings after a full count had
been seen, and then everything it touches was counted once more.

## Against other tools

Of the 163 comparisons with other tools in [learner_benchmark.md](learner_benchmark.md) and its tables, 119 are
significantly better, 44 have no significant difference and none is significantly worse (128, 35 and none in 1.6.0). In
two of the 44 the other tool has the higher number, OpenPronounce 1.1.0 both times, on French learners from Hong Kong (L3HK,
0.579 against 0.562, p = 0.48, and 0.578 against 0.570 without the most advanced ones). Its distilled English model is level on
the marked sounds of L2-ARCTIC (0.753 for both, p = 0.90).

| other tool | better | no significant difference | worse |
|---|---:|---:|---:|
| OpenPronounce 1.1.0 | 37 | 21 | 0 |
| OpenPronounce 1.1.0, distilled | 16 | 11 | 0 |
| Azure | 22 | 7 | 0 |
| Lingolix | 9 | 3 | 0 |
| TonePerfect | 18 | 1 | 0 |
| Chivox | 17 | 1 | 0 |
