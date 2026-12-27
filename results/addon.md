# Listening with Ciada and an add-on

Until 1.6.0 Pronunciada listened with a 52 MB copy of [ZIPA](https://github.com/lingjzhu/zipa), which it downloaded at
first use. It now listens with [Ciada](https://github.com/moglearn/ciada), the forced aligner that also gives it the
times of words and sounds, and a 9.7 MB add-on of its own. Nothing is downloaded after `pip install`.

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
| size | 52 MB, downloaded | 10.2 MB in Ciada, 9.7 MB in the package |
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
