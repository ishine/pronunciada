# Settings

Pronunciada needs no configuration. These environment variables are the supported ones; each is read
when a `Scorer` is created or a recording is scored.

| Variable | Default | What it does |
|---|---|---|
| `PRONUNCIADA_MAX_AUDIO_S` | `120` | Longest recording accepted, in seconds. Memory grows with length: about 0.4 GB at 10 s, 1.1 GB at one minute and 2.8 GB at two. `0` removes the limit. |
| `PRONUNCIADA_AGAIN` | on | `0` turns off the second listen to doubtful words. Scoring is then faster, and a word near the pass line can change more with the exact start of the recording. |
| `PRONUNCIADA_CARRIER` | unset | `1` extends the lone-word fix from French to English, German, Spanish, Italian, Russian, Japanese and Mandarin ([results/shortword_carriers.md](../results/shortword_carriers.md)); `0` turns it off everywhere. |
| `PRONUNCIADA_NOT_HEARD` | on | `0` turns off the rule that scores a recording with no speech as 0 ([AUDIO_CHECK.md](AUDIO_CHECK.md)). |
| `PRONUNCIADA_WORD_LONE` | on | `0` scores a single-word prompt with the sentence-trained word model, as before 1.3 ([results/shortword_lone.md](../results/shortword_lone.md)). |
| `PRONUNCIADA_SOUND_LONE` | on | `0` scores the sounds of a single-word prompt with the sentence-trained sound model, as before 1.3.1 ([results/shortword_sounds.md](../results/shortword_sounds.md)). |
| `PRONUNCIADA_TONE_ISOLATED` | on | `0` turns off the tone model for one-syllable Mandarin prompts. |
| `PRONUNCIADA_PERMISSIVE` | unset | `1` uses the Korean and Mandarin aspiration model trained without share-alike data and leaves out the second scoring network ([LICENSING.md](LICENSING.md)). |

A value that is not a number where a number is expected is an error that names the variable.

Other `PRONUNCIADA_*` variables appear in the source and in the pages under `results/`. They switch
single parts of the scorer on or off so that a benchmark can be repeated with and without a change.
They are not part of the supported interface and can change or disappear in any release. The
published figures were all measured with them unset.

## Threads and processes

- Recent official builds of ONNX Runtime send usage events to Microsoft unless `ORT_DISABLE_TELEMETRY=1` is set before
  they start. `import pronunciada` sets it. If your program imports `onnxruntime` first, set it yourself.
- One `Scorer` can be used from several threads. Calls give the same results as one after the other.
- For many recordings use `score_many`. It starts several processes and scores the recordings side by side, which is
  more than three times as fast on a laptop as one after the other ([results/speed_2026-12-28.md](../results/speed_2026-12-28.md)):

  ```python
  from pronunciada import score_many

  if __name__ == "__main__":
      jobs = [("one.wav", "It was a beautiful day"), ("two.wav", "See you tomorrow")]
      for result in score_many(jobs, lang="en"):
          print(result if isinstance(result, Exception) else round(result.prob, 2))
  ```

  A recording that cannot be scored gives its exception in the list, and the others go on. `workers=` sets how many
  recordings are scored at a time. The default is one for each core, at most 16. Every two take up to 0.6 GB of memory.
  To mix languages, give `(audio, text, lang)`. The results are without the evidence that `rescore` and
  `result.contrast()` read, so that a long list fits in memory. Use `Scorer.score` where you need those.
- The same recording gives the same numbers every time on one machine with the same `threads=`. The
  speech models compute in 8 bits, so another thread count or another CPU rounds differently. Set `threads=` where
  a test compares exact scores, and leave a margin around a pass mark.
- `pronunciada.score(...)` keeps one `Scorer` per language and set of options, and is safe to call
  from several threads.
- The bundled server scores one request at a time ([SERVER.md](SERVER.md)).

## The models

Everything comes with the installation, and nothing is downloaded at run time. [Ciada](https://github.com/moglearn/ciada),
a dependency, brings the speech model that hears the recording. Pronunciada adds a 20 MB network that reads what Ciada
heard and tells close sounds apart (`pronunciada/data/addon.onnx`), and its scoring networks. A program that uses both
libraries loads the speech model once for each.

## Keeping many results

A result keeps what `rescore` needs, 4 to 5.5 MB each. To store many, keep `result.to_dict()` and let the
result go.
