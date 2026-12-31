"""Write the Samples and Docs pages of the site, and the shared top bar and footer of the home page.

    python scripts/graphics/make_pages.py

site/samples/index.html shows the nine recordings in site/samples/ with exactly what Pronunciada
returned for each (the .json beside every .mp3), next to what the corpus experts marked.
site/docs/index.html is the getting-started page; its two tables are read from README.md, so the
page cannot drift from it.
"""
from __future__ import annotations

import html
import json
import re

from common import ROOT
from site_shell import DEMO, GITHUB, demo_page, fill_home, shell

SAMPLES = ROOT / "site/samples"
esc = html.escape
LANG = {"en": "English", "zh": "Mandarin", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "ko": "Korean"}
LEARNERS = ("en-learner-1", "en-learner-2", "zh-learner-1")
CLEAN = ("es-native", "fr-native", "de-native", "ja-native", "ko-native", "en-clean")
CORPUS = {"speechocean762": "https://www.openslr.org/101/", "FLEURS": "https://huggingface.co/datasets/google/fleurs",
          "OMPAL": f"{GITHUB}/blob/main/site/samples/ATTRIBUTION.md"}


def load(name: str) -> dict:
    return json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))


def pct(v: float) -> str:
    return f"{100 * v:.0f}%"


PLAY = ('<button class="t-play" type="button" aria-label="Play: {label}"><svg viewBox="0 0 24 24" aria-hidden="true">'
        '<path class="go" d="M8 5v14l11-7z"/><path class="stop" d="M7 7h10v10H7z"/></svg></button>')
# The word or character the experts marked in each learner recording, as it is written in the sentence
MARKED = {"en-learner-1": "float", "en-learner-2": "register", "zh-learner-1": "口"}


def sentence(name: str) -> str:
    """The sentence as written. A word below 0.5 is .low, what the experts marked is <u>, and every word carries its times."""
    d = load(name)
    text, at, out = d["meta"]["text"], 0, []
    for w in d["result"]["words"]:
        i = text.index(w["text"], at)
        inner = esc(w["text"])
        if name in MARKED:
            inner = inner.replace(MARKED[name], f"<u>{MARKED[name]}</u>")
        out.append(esc(text[at:i]))
        out.append(f'<span class="w{" low" if w["prob"] < 0.5 else ""}" data-s="{w["start"]:.2f}">{inner}</span>')
        at = i + len(w["text"])
    return "".join(out) + esc(text[at:])


def notes(name: str) -> tuple[str, str]:
    """(what the experts marked, what Pronunciada said) for a learner recording, checked against the data."""
    d = load(name)
    words, marked = d["result"]["words"], d["meta"]["experts"]["marked"]
    low = min(words, key=lambda w: w["prob"])
    if name == "en-learner-1":
        assert marked == [{"word": "FLOAT", "said": "<DEL>", "expected": "L"}] and low["text"] == "float" and low["prob"] < 0.5
        return "The /l/ in “float” was left out.", f"Caught it. “float” scored {pct(low['prob'])}."
    if name == "en-learner-2":
        assert marked == [{"word": "REGISTER", "said": "IH", "expected": "EH"}] and low["text"] == "register" and low["prob"] >= 0.5
        return ("The first vowel of “register” was said as /ɪ/, not /ɛ/.",
                f"Missed it. “register” scored lowest, but passed with {pct(low['prob'])}.")
    if name == "zh-learner-1":
        assert marked == [{"word": "口", "said": "wrong tone", "expected": "tone"}] and low["text"] == "四口" and low["prob"] < 0.5
        tones = {s["text"]: s["tone_prob"] for w in words for s in w["syllables"]}
        assert min(tones, key=tones.get) == "口"
        return "The tone of 口 was wrong.", f"Caught it. The tone of 口 scored {pct(tones['口'])}."
    raise KeyError(name)


def take(name: str, big: bool) -> str:
    """One recording: a play button, the sentence, and beside or below it what there is to know."""
    d = load(name)
    r, who = d["result"], d["meta"]["speaker"]
    lang = LANG[r["lang"]]
    last = r["words"][-1]["end"] + 0.15
    first = max(0.0, r["words"][0]["start"] - 0.15)
    play = PLAY.format(label=esc(d["meta"]["text"]))
    top = f'<article class="take{" big" if big else ""}" id="{name}" data-src="{name}.mp3" data-t0="{first:.2f}" data-t1="{last:.2f}">{play}'
    said = f'<p class="t-said" lang="{r["lang"]}">{sentence(name)}</p>'
    if not big:
        return f'{top}{said}<p class="t-who">{lang}<span>{"Learner" if "learner" in who else "Native speaker"}</span></p></article>'
    expert, ours = notes(name)
    return (f'{top}<div><p class="t-who">{esc(who[0].upper() + who[1:])}</p>{said}'
            f'<dl><dt>Experts</dt><dd>{expert}</dd><dt>Pronunciada</dt><dd>{ours}</dd></dl></div></article>')


SAMPLES_CSS = """
main.samples h1{max-width:none}
main.samples .lead{max-width:640px;margin-bottom:0}
.lead u,.t-said u{text-decoration:underline;text-decoration-thickness:2px;text-underline-offset:.16em}
.lead b,.t-said .low{font-weight:inherit;color:#1d4ed8}
main.samples h2{margin:128px 0 14px}
main.samples h2 + p{max-width:640px;margin:0 0 40px}
.take{scroll-margin-top:62px;display:grid;grid-template-columns:56px minmax(0,1fr);column-gap:40px;align-items:center;border-top:1px solid var(--rule)}
.take p{margin:0}
.t-play{width:44px;height:44px;padding:0;border:0;border-radius:50%;background:#efeeec;color:#101114;cursor:pointer;display:grid;place-items:center}
.t-play:hover{background:#e2e1de}
.t-play:focus-visible{outline:2px solid #4775fd;outline-offset:3px}
.t-play svg{width:19px;height:19px;fill:currentColor}
.t-play .stop,.playing .t-play .go{display:none}
.playing .t-play .stop{display:inline}
.playing .t-play{background:#101114;color:#fff}
.t-said{font-family:var(--display),"Noto Sans CJK SC","PingFang SC","Hiragino Sans","Apple SD Gothic Neo",sans-serif;font-weight:300;letter-spacing:-.02em}
.playing .t-said{color:#a5a5aa}
.playing .t-said .w:not(.said){color:inherit}
.playing .t-said .said:not(.low){color:#101114}
.t-who{font-size:15px;line-height:22px;color:var(--soft)}
/* learners */
.takes{margin-top:88px}
.take.big{align-items:start;padding:60px 0 64px}
.take.big .t-play{width:56px;height:56px;margin-top:32px}
.take.big .t-play svg{width:23px;height:23px}
.take.big .t-said{margin:8px 0 26px;font-size:clamp(34px,5vw,56px);line-height:1.18;letter-spacing:-.035em}
.take dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:6px 24px;margin:0;font-size:17px;line-height:27px}
.take dt{color:var(--soft)}
.take dd{margin:0}
/* correct speech */
.row .take{grid-template-columns:56px minmax(0,1fr) 150px;padding:24px 0}
.row .t-said{font-size:23px;line-height:33px}
.row .t-who{color:inherit}
.row .t-who span{display:block;color:var(--soft)}
.credit{margin:40px 0 0;font-size:14px;line-height:22px;color:var(--soft)}
.yours{padding:0 0 24px}
.yours p{margin-bottom:28px!important}
@media (max-width:660px){
  main.samples h2{margin-top:88px}
  .takes{margin-top:56px}
  .take{scroll-margin-top:94px;column-gap:16px;grid-template-columns:44px minmax(0,1fr)}
  .take.big{padding:36px 0 40px}
  .take.big .t-play{width:44px;height:44px;margin-top:0;grid-column:1}
  .take.big > div{display:contents}
  .take.big .t-who{align-self:center}
  .take.big .t-said,.take.big dl{grid-column:1/-1}
  .take.big .t-said{margin:20px 0 18px}
  .take.big .t-play{align-self:center}
  .take dl{grid-template-columns:1fr;gap:0;font-size:16px;line-height:25px}
  .take dd + dt{margin-top:12px}
  .row .take{grid-template-columns:44px minmax(0,1fr);align-items:start;padding:22px 0}
  .row .t-said{font-size:20px;line-height:29px;padding-top:7px}
  .row .t-who{grid-column:2;margin-top:6px;font-size:14px;color:var(--soft)}
  .row .t-who span{display:inline-block;text-transform:lowercase}
  .row .t-who span::before{content:", "}
}
"""

SAMPLES_JS = """
(function(){
  var now=null;
  function stop(){
    if(!now)return;
    now.audio.pause();now.take.classList.remove('playing');
    now.take.querySelectorAll('.said').forEach(function(w){w.classList.remove('said');});
    now=null;
  }
  function tick(){
    if(!now)return;
    var t=now.audio.currentTime;
    if(now.audio.ended||t>=now.end)return stop();
    now.words.forEach(function(w){w.classList.toggle('said',t>=+w.dataset.s-.04);});
    requestAnimationFrame(tick);
  }
  document.querySelectorAll('.take').forEach(function(c){
    var audio=null;
    c.querySelector('.t-play').addEventListener('click',function(){
      var mine=now&&now.take===c;
      stop();
      if(mine)return;
      audio=audio||new Audio(c.dataset.src);
      var me=now={take:c,audio:audio,end:+c.dataset.t1,words:c.querySelectorAll('.w')};
      c.classList.add('playing');
      audio.currentTime=+c.dataset.t0;
      audio.play().then(function(){if(now===me)tick();else audio.pause();},function(){if(now===me)stop();});
    });
  });
})();
"""


def samples_page() -> str:
    assert load("en-clean")["meta"]["experts"]["marked"] == []
    clean = [w["prob"] for n in CLEAN for w in load(n)["result"]["words"]]
    assert min(clean) >= 0.5, "a word of a correct recording is below 0.5: rewrite the section"
    links = " · ".join(f'<a href="{url}">{name}</a>' for name, url in CORPUS.items())
    body = f"""<h1>Samples</h1>
<p class="lead">Real recordings from public test sets. Human experts marked the <u>underlined</u> words, and Pronunciada flagged the <b>blue</b> ones.</p>
<div class="takes">{"".join(take(n, True) for n in LEARNERS)}</div>

<h2>Correct speech</h2>
<p>A checker should leave these alone. The lowest of the {len(clean)} words scored {pct(min(clean))}.</p>
<div class="row">{"".join(take(n, False) for n in CLEAN)}</div>
<p class="credit">Recordings: {links}. CC BY 4.0.</p>

<div class="yours">
<h2>Try your own voice</h2>
<p>It runs in your browser, and nothing is uploaded.</p>
<div class="pills"><a class="pill dark" href="{DEMO}">Open the demo</a></div>
</div>"""
    return shell(path="samples/", title="Samples: nine recordings and the scores they got", active="samples", main_class="samples",
                 desc="Nine recordings from public test sets, scored by Pronunciada. Three learners are shown next to what human experts marked. "
                      "The speakers are four learners and five native speakers in seven languages.",
                 body=body, css=SAMPLES_CSS, script=SAMPLES_JS)


# ---- docs ----------------------------------------------------------------------------------

def md_inline(text: str) -> str:
    """The little Markdown the README's tables use: code, links (made absolute to GitHub) and nothing else."""
    out = esc(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)

    def link(m):
        href = m.group(2)
        if not href.startswith("http"):
            href = f"{GITHUB}/{'tree' if href.endswith('/') else 'blob'}/main/{href}"
        return f'<a href="{href}">{m.group(1)}</a>'
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, out)


def md_table(readme: str, first_cell: str, head: tuple[str, ...] | None = None) -> str:
    """The README table whose first body row starts with first_cell, as HTML."""
    lines = readme.split("\n")
    at = next(i for i, l in enumerate(lines) if l.startswith(f"| {first_cell} |"))
    start = at
    while lines[start - 1].startswith("|"):
        start -= 1
    end = at
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines[start:end]]
    header, body = rows[0], rows[2:]
    header = list(head) if head else header
    th = "".join(f"<th>{esc(h)}</th>" for h in header)
    trs = "".join("<tr>" + "".join(f"<td>{md_inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f'<div class="tw"><table class="dt"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


DOCS_CSS = """
main.docs h1{max-width:none}
main.docs > p,main.docs > ul{max-width:720px}
main.docs .lead{max-width:680px;margin-bottom:56px}
main.docs h2{margin:112px 0 22px}
main.docs pre{max-width:860px}
.tw{overflow-x:auto;margin:26px 0 30px;-webkit-overflow-scrolling:touch}
table.dt{border-collapse:collapse;width:100%;min-width:560px;font-size:15.5px;line-height:24px}
.dt th{font-weight:500;font-size:13px;line-height:19px;color:var(--soft);text-align:left;padding:0 20px 10px 0}
.dt td{padding:13px 20px 13px 0;border-top:1px solid var(--rule);vertical-align:top}
.dt td:first-child{white-space:nowrap;font-weight:500}
.dt code{font-size:13.5px}
.guides{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin:32px 0 0}
.guides a{display:flex;flex-direction:column;gap:8px;min-height:164px;padding:26px 28px 24px;border-radius:20px;background:var(--card);box-shadow:0 0 0 1px rgba(0,0,0,.07),0 1px 2px rgba(0,0,0,.04);text-decoration:none}
.guides a:hover{box-shadow:0 0 0 1px rgba(0,0,0,.2),0 1px 2px rgba(0,0,0,.04)}
.guides b{font-family:var(--display);font-weight:400;font-size:21px;line-height:27px;letter-spacing:-.015em}
.guides span{font-size:15px;line-height:23px;color:var(--soft)}
.film{display:block;width:100%;max-width:860px;height:auto;aspect-ratio:16/9;margin:30px 0 0;border-radius:20px;background:#f5f5f1;box-shadow:0 0 0 1px rgba(0,0,0,.07),0 1px 2px rgba(0,0,0,.04)}
.docs-end{margin-top:120px}
@media (max-width:980px){
  .guides{grid-template-columns:1fr 1fr}
}
@media (max-width:660px){
  main.docs h2{margin-top:80px}
  .guides{grid-template-columns:1fr}
  .guides a{min-height:0}
  .dt td:first-child{white-space:normal}
}
"""

GUIDES = (
    ("Build a practice loop", "Find the weakest sound, play the learner's word next to a model recording and score the retry.", "docs/PRACTICE_LOOP.md"),
    ("How it is built", "How the speech model, the adapter, the scoring and the calibration fit together.", "docs/DESIGN.md"),
    ("Reproduce the benchmarks", "Where each test set comes from and the commands that score it.", "docs/benchmarks_data.md"),
    ("The sounds of each language", "Every sound Pronunciada can expect in each language.", "docs/PHONES.md"),
    ("The C++ core", "The same scores without Python for phones and the browser.", "docs/CPP_PORT.md"),
    ("Licenses", "Where the code, the model and every data file came from and how each is licensed.", "docs/LICENSING.md"),
)


WAYS = """\
| Where | How | Details |
| --- | --- | --- |
| Command line | `pronunciada check clip.wav "Buenos días" --lang es` | [docs/CLI.md](docs/CLI.md) |
| Local HTTP server | `pronunciada serve --port 8765` | [docs/SERVER.md](docs/SERVER.md) |
| In place of Azure | `pronunciada serve --azure-compat` answers in Azure's JSON layout | [docs/AZURE_COMPAT.md](docs/AZURE_COMPAT.md) |
| Browser, C and C++ | the scoring core in C++, with a WebAssembly build; it gives the Python package's numbers in every language | [docs/CPP_PORT.md](docs/CPP_PORT.md) |
| Pipecat voice agents | `pip install pipecat-pronunciada` scores each turn the learner speaks | [pipecat-pronunciada](https://github.com/moglearn/pipecat-pronunciada) |
"""


def docs_page() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    langs = md_table(readme, "English")
    ways = md_table(WAYS, "Command line")
    for _, _, path in GUIDES:
        assert (ROOT / path).exists(), path
    guides = "".join(f'<a href="{GITHUB}/blob/main/{path}"><b>{name}</b><span>{what}</span></a>' for name, what, path in GUIDES)
    body = f"""<h1>Docs</h1>
<p class="lead">Pronunciada is a Python package that needs no account and no key. The models come with it, so nothing is downloaded later. Scoring runs on your machine and no recording leaves it.</p>

<pre>pip install pronunciada</pre>
<pre>import pronunciada

result = pronunciada.score("clip.wav", "It was a beautiful day for a float", lang="en")

result.prob                <span class="c"># 0.71, the sentence</span>
result.words[7].prob       <span class="c"># 0.30, the word "float"</span>
result.words[7].phones     <span class="c"># f 0.87, l 0.19, oʊ 0.22, t 0.89</span></pre>
<p>You give it a recording and the text the speaker was reading. It returns the probability, from 0 to 1, that a human rater would accept each sound, each word and the sentence. The numbers above come from the first recording on the <a href="../samples/">samples page</a>.</p>

<h2>Languages</h2>
<p>These ten have their own dictionaries and models.</p>
{langs}
<p><code>pip install "pronunciada[all]"</code> installs every language. The Japanese extra adds about 300 MB of dictionaries.</p>
<p>25 more languages are read by spelling rules: Arabic, Bulgarian, Catalan, Croatian, Czech, Danish, Dutch, Filipino, Finnish, Greek, Hebrew, Hindi, Hungarian, Indonesian, Malay, Norwegian, Polish, Romanian, Slovak, Swahili, Swedish, Thai, Turkish, Ukrainian and Vietnamese. They are scored without tone, stress or length checks and were tested on native speakers only. Their codes are in the <a href="{GITHUB}/blob/main/docs/LANGUAGES.md#extended">language guide</a>.</p>

<h2>More than one recording</h2>
<p>Create a <code>Scorer</code> once and reuse it, so the model is loaded once.</p>
<pre>from pronunciada import Scorer

scorer = Scorer("zh")
result = scorer.score("clip.wav", "我家有四口人")</pre>
<p>Besides the probabilities, a result has the timing of every sound and word, fluency and completeness scores, the tone of each Mandarin syllable and a score for each Mandarin character, and warnings when a recording is clipped, noisy or mostly silence. <code>result.contrast(word, sound, against="i")</code> checks whether the speaker said the expected sound or the named one. A drill on “ship” and “sheep” needs that check.</p>

<h2>Outside Python</h2>
{ways}

<h2>In a Pipecat voice agent</h2>
<p><a href="https://github.com/moglearn/pipecat-pronunciada">pipecat-pronunciada</a> is a processor for <a href="https://github.com/pipecat-ai/pipecat">Pipecat</a> pipelines. It goes after the voice activity detector and scores each turn the learner speaks. In this 40-second walkthrough a learner interrupts the tutor, and the tutor answers with a tip for the weakest sound in "float".</p>
<pre>pip install pipecat-pronunciada</pre>
<video class="film" controls playsinline preload="none" poster="../assets/pipecat.jpg" aria-label="Pronunciada in a Pipecat pipeline, a 40-second terminal walkthrough">
<source src="../assets/pipecat.mp4?v=35a53919" type="video/mp4">
<track kind="captions" src="../assets/pipecat.vtt" srclang="en" label="English">
</video>

<h2>Guides</h2>
<div class="guides">{guides}</div>

<div class="cta docs-end">
  <div>
    <h2>Listen before you install</h2>
    <p>You can listen to nine scored recordings or try your own voice in the browser.</p>
    <div class="pills">
      <a class="pill light" href="../samples/">Samples</a>
      <a class="pill light" href="{DEMO}">Try it in your browser</a>
    </div>
  </div>
<pre>pronunciada check clip.wav \\
  "Buenos días" --lang es</pre>
</div>"""
    return shell(path="docs/", title="Docs: install Pronunciada and score a recording", active="docs", main_class="docs",
                 desc="Install Pronunciada with pip and score a recording in three lines of Python. It covers 35 languages and also runs from the "
                      "command line, as a local HTTP server and in an Azure-compatible mode.",
                 body=body, css=DOCS_CSS)


def fill(name: str, block: str) -> None:
    """Write one generated block into the hand-written home page."""
    page = (ROOT / "site/index.html").read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- gen:{name} -->).*?(<!-- /gen:{name} -->)", re.S)
    assert pattern.search(page), f"marker gen:{name} is missing from site/index.html"
    (ROOT / "site/index.html").write_text(pattern.sub(lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", page), encoding="utf-8")


SITE = "https://pronunciada.dev/"
PATHS = ("", "benchmarks/", "benchmarks/languages/", "benchmarks/device/", "benchmarks/method/", "samples/", "demo/", "docs/")


def jsonld() -> str:
    """What the project is, in the form search engines read (schema.org)."""
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "pronunciada/__init__.py").read_text(encoding="utf-8")).group(1)
    data = {
        "@context": "https://schema.org", "@type": "SoftwareApplication", "name": "Pronunciada",
        "description": "Open-source pronunciation assessment for 35 languages that runs on the device. It scores each sound, "
                       "each word and the sentence of a language learner's recording.",
        "url": SITE, "applicationCategory": "DeveloperApplication", "operatingSystem": "macOS, Linux",
        "softwareVersion": version, "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "downloadUrl": "https://pypi.org/project/pronunciada/",
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "author": {"@type": "Organization", "name": "Moglearn", "url": "https://moglearn.com"},
        "sameAs": [GITHUB, "https://pypi.org/project/pronunciada/", "https://huggingface.co/kimitonatsu/pronunciada"],
    }
    return f'<script type="application/ld+json">{json.dumps(data, ensure_ascii=False)}</script>'


def crawl_files() -> None:
    """robots.txt and sitemap.xml: every page of the site, with the day its file last changed in git."""
    import subprocess
    urls = []
    for path in PATHS:
        day = subprocess.run(["git", "log", "-1", "--format=%cs", "--", f"site/{path}index.html"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        urls.append(f"  <url><loc>{SITE}{path}</loc>" + (f"<lastmod>{day}</lastmod>" if day else "") + "</url>")
    (ROOT / "site/sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                           + "\n".join(urls) + "\n</urlset>\n", encoding="utf-8")
    (ROOT / "site/robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n", encoding="utf-8")


if __name__ == "__main__":
    fill_home()
    fill("jsonld", jsonld())
    crawl_files()
    (SAMPLES / "index.html").write_text(samples_page(), encoding="utf-8")
    demo = ROOT / "site/demo/index.html"
    demo.parent.mkdir(parents=True, exist_ok=True)
    demo.write_text(demo_page(), encoding="utf-8")
    out = ROOT / "site/docs/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(docs_page(), encoding="utf-8")
    print("wrote site/samples/index.html and site/docs/index.html; filled the top bar and footer of site/index.html")
