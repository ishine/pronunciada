"""Write the Samples and Docs pages of the site, and the shared top bar and footer of the home page.

    python scripts/graphics/make_pages.py

site/samples/index.html plays the examples in site/samples/clips/ and draws exactly what Pronunciada returned for each.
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
LANG = {"en": "English", "zh": "Mandarin", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "ko": "Korean",
        "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "bg": "Bulgarian", "ca": "Catalan", "hr": "Croatian",
        "cs": "Czech", "da": "Danish", "nl": "Dutch", "fil": "Filipino", "fi": "Finnish", "el": "Greek", "he": "Hebrew", "hi": "Hindi",
        "hu": "Hungarian", "id": "Indonesian", "ms": "Malay", "nb": "Norwegian", "pl": "Polish", "ro": "Romanian", "sk": "Slovak",
        "sw": "Swahili", "sv": "Swedish", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese"}
CORPUS = {"speechocean762": "https://www.openslr.org/101/", "FLEURS": "https://huggingface.co/datasets/google/fleurs",
          "OMPAL": f"{GITHUB}/blob/main/site/samples/ATTRIBUTION.md"}

CLIPS = json.loads((SAMPLES / "clips/index.json").read_text(encoding="utf-8"))["items"]
RTL = ("ar", "he")


SAMPLES_CSS = """
main.samples h1{max-width:none}
.sampler{display:grid;grid-template-columns:304px minmax(0,1fr);margin-top:40px;border-radius:24px;background:var(--card);box-shadow:0 0 0 1px rgba(0,0,0,.09);overflow:hidden}
/* the list */
.pick{padding:30px 18px 24px;background:#f6f6f5;border-right:1px solid rgba(0,0,0,.07)}
.pick h2{margin:0 0 8px 12px;font-family:inherit;font-weight:500;font-size:14px;line-height:20px;letter-spacing:0;color:#101114}
.pick ul+h2{margin-top:26px}
.pick ul{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
.pick li{margin:0;padding:0}
.pick button{display:block;width:100%;padding:5px 0 5px 12px;border:0;border-radius:8px;background:none;color:#55565c;font:inherit;font-size:14px;line-height:21px;text-align:left;white-space:nowrap;cursor:pointer}
.pick button:hover{color:#101114;background:rgba(0,0,0,.05)}
.pick button[aria-pressed=true]{color:#fff;background:#101114}
.pick button:focus-visible,.sm-play:focus-visible{outline:2px solid #4775fd;outline-offset:2px}
/* the result */
.scored{display:flex;flex-direction:column;min-width:0;padding:34px 40px 32px}
.scored p{margin:0}
.p-top{display:flex;justify-content:space-between;align-items:baseline;gap:20px;font-size:15px;line-height:22px;color:var(--soft)}
.p-top b{font-weight:500;color:#101114;font-variant-numeric:tabular-nums}
.p-words{flex:1;display:flex;flex-wrap:wrap;align-content:center;gap:34px 30px;padding:44px 0 40px}
.p-word>b{display:block;font-family:var(--display),"Noto Sans CJK SC","PingFang SC","Hiragino Sans","Apple SD Gothic Neo",sans-serif;font-weight:400;font-size:34px;line-height:42px;letter-spacing:-.025em}
.p-word>small{display:block;font-size:14px;line-height:20px;color:var(--soft);font-variant-numeric:tabular-nums}
.p-word.low>b,.p-word.low>small{color:#1d4ed8}
.sounds{display:flex;gap:6px;direction:ltr;margin-top:14px}
.sounds span{width:26px;font-size:15px;line-height:20px;text-align:center;color:#55565c}
.sounds i{display:block;height:44px;margin:0 0 6px;border-radius:5px;background:linear-gradient(#c6c7ce,#c6c7ce) bottom/100% var(--v) no-repeat #f1f1f2}
.sounds .low{color:#1d4ed8}
.sounds .low i{background-image:linear-gradient(#1d4ed8,#1d4ed8)}
.sounds .tone{width:54px}
.sounds small{display:block;font-size:12px;line-height:16px;font-variant-numeric:tabular-nums}
.long .p-words{gap:26px 22px;padding:36px 0 32px}
.long .p-word>b{font-size:23px;line-height:30px;letter-spacing:-.015em}
.long .p-word>small{font-size:13px;line-height:18px}
.long .sounds{gap:3px;margin-top:8px}
.long .sounds span{width:20px;font-size:13px;line-height:18px}
.long .sounds i{height:24px;margin-bottom:3px;border-radius:4px}
.long .sounds .tone{width:44px}
.long .sounds small{display:none}
.p-word.now{background:#eef2ff;box-shadow:0 0 0 8px #eef2ff;border-radius:3px}
.p-note{min-height:26px;font-size:17px;line-height:26px;color:#101114}
.p-bar{display:flex;align-items:center;gap:20px;margin-top:20px;padding-top:24px;border-top:1px solid rgba(0,0,0,.08)}
.sm-play{flex:none;width:56px;height:56px;padding:0;border:0;border-radius:50%;background:#101114;color:#fff;cursor:pointer;display:grid;place-items:center}
.sm-play:hover{background:#34353a}
.sm-play svg{width:24px;height:24px;fill:currentColor}
.sm-play .stop,.on .sm-play .go{display:none}
.on .sm-play .stop{display:inline}
.p-wave{flex:1;display:flex;align-items:center;justify-content:space-between;min-width:0;height:44px}
.p-wave i{width:3px;border-radius:2px;background:#cfcfd4}
.p-wave i.at{background:#1d4ed8}
.p-bar a{font-size:14px}
.fine{margin:22px 0 0!important;max-width:none;font-size:14px;line-height:22px;color:var(--soft)}
.own{display:flex;align-items:center;justify-content:space-between;gap:24px;margin:88px 0 104px;padding-top:36px;border-top:1px solid rgba(0,0,0,.1)}
.own h2{margin:0}
@media (max-width:1000px){
  .sampler{grid-template-columns:minmax(0,1fr)}
  .pick{padding:20px 0 18px;border-right:0;border-bottom:1px solid rgba(0,0,0,.07)}
  .pick h2{margin:0 20px 8px}
  .pick ul+h2{margin-top:18px}
  .pick ul{display:flex;gap:6px;overflow-x:auto;padding:2px 20px 4px;scrollbar-width:none}
  .pick ul::-webkit-scrollbar{display:none}
  .pick li{flex:none}
  .pick button{padding:7px 14px;border-radius:99px;background:#fff;color:#101114;box-shadow:inset 0 0 0 1px rgba(0,0,0,.1)}
}
@media (max-width:660px){
  .sampler{margin-top:26px;border-radius:20px}
  .scored{padding:24px 20px 22px}
  .p-words{gap:26px 20px;padding:30px 0}
  .p-word>b{font-size:28px;line-height:36px}
  .sounds{gap:4px;margin-top:10px;flex-wrap:wrap}
  .sounds span{width:23px;font-size:14px}
  .sounds i{height:34px}
  .long .p-words{gap:20px 16px}
  .long .p-word>b{font-size:20px;line-height:27px}
  .long .sounds span{width:17px;font-size:12px}
  .p-note{font-size:16px;line-height:24px}
  .p-bar{gap:14px;margin-top:16px;padding-top:18px}
  .sm-play{width:50px;height:50px}
  .p-wave i:nth-child(2n){display:none}
  .own{flex-direction:column;align-items:flex-start;margin:64px 0 72px;padding-top:28px}
}
"""

SAMPLES_JS = """
(function(){
  var clips=JSON.parse(document.getElementById('clips').textContent),box=document.querySelector('.scored'),audio=new Audio(),kept={},cur=null,wanted=null;
  var words=box.querySelector('.p-words'),wave=box.querySelector('.p-wave'),note=box.querySelector('.p-note'),who=box.querySelector('.p-who'),sum=box.querySelector('.p-sum'),raw=box.querySelector('.p-bar a');
  audio.preload='none';
  function el(tag,cls,text){var e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;}
  function num(v){return Math.round(100*v);}
  function meter(name,v){var c=el('span',v<.5?'low':''),i=el('i');i.style.setProperty('--v',Math.max(6,num(v))+'%');c.append(i,document.createTextNode(name),el('small','',num(v)));return c;}
  function draw(c,r){
    cur=c;words.replaceChildren();wave.replaceChildren();
    var n=0;
    r.words.forEach(function(w){
      var d=el('div','p-word'+(w.prob<.5?' low':'')),row=el('div','sounds');
      d.dataset.s=Math.max(0,w.start-c.cut);d.dataset.e=w.end-c.cut;
      w.phones.forEach(function(p){row.append(meter(p.ipa,p.prob));});
      if(c.lang==='zh')w.syllables.forEach(function(s){
        if(s.tone_prob==null)return;
        var m=meter(s.tone_expected===5?'no tone':'tone '+s.tone_expected,s.tone_prob);m.classList.add('tone');row.append(m);
      });
      n+=row.children.length;d.append(el('b','',w.text),el('small','',num(w.prob)),row);words.append(d);
    });
    box.classList.toggle('long',n>30);
    words.lang=c.lang;words.dir=c.rtl?'rtl':'ltr';
    c.wave.forEach(function(h){var i=el('i');i.style.height=h+'%';wave.append(i);});
    who.textContent=c.who;sum.textContent=num(r.prob);note.textContent=c.note||'';raw.href='clips/'+c.name+'.json';
  }
  function mark(t){
    [].forEach.call(words.children,function(w){w.classList.toggle('now',t>=+w.dataset.s-.03&&t<+w.dataset.e+.03);});
    [].forEach.call(wave.children,function(b,k){b.classList.toggle('at',k<wave.children.length*t/cur.length);});
  }
  function stop(){audio.pause();box.classList.remove('on');if(cur)mark(-1);}
  function tick(){
    if(!box.classList.contains('on'))return;
    if(audio.ended)return stop();
    mark(audio.currentTime);requestAnimationFrame(tick);
  }
  function play(){
    var c=cur,src='clips/'+c.name+'.mp3';
    if(audio.getAttribute('src')!==src)audio.src=src;
    audio.currentTime=0;box.classList.add('on');mark(0);
    audio.play().then(tick,function(){if(cur===c&&audio.paused)stop();});
  }
  function pick(name,sound){
    var c=clips.filter(function(x){return x.name===name;})[0];wanted=name;
    document.querySelectorAll('.pick button').forEach(function(b){b.setAttribute('aria-pressed',b.dataset.clip===name);});
    if(sound){stop();audio.src='clips/'+name+'.mp3';audio.play().catch(function(){});}      // started inside the click, as phones require
    (kept[name]=kept[name]||fetch('clips/'+name+'.json').then(function(r){return r.json();})).then(function(r){
      if(wanted!==name)return;
      draw(c,r);
      if(sound&&!audio.ended){box.classList.add('on');tick();}
    },function(){delete kept[name];});
  }
  document.querySelectorAll('.pick button').forEach(function(b){b.addEventListener('click',function(){pick(b.dataset.clip,true);});});
  box.querySelector('.sm-play').addEventListener('click',function(){if(box.classList.contains('on'))stop();else if(cur)play();});
  pick(clips[0].name,false);
})();
"""


def samples_page() -> str:
    links = " · ".join(f'<a href="{url}">{name}</a>' for name, url in CORPUS.items())
    learners = [c for c in CLIPS if c["note"]]
    natives = sorted((c for c in CLIPS if not c["note"]), key=lambda c: LANG[c["lang"]])
    data = [{"name": c["name"], "lang": c["lang"], "who": f'{LANG[c["lang"]]}, {"learner" if c["note"] else "native speaker"}', "note": c["note"], "cut": c["cut"],
             "length": c["length"], "wave": c["wave"], "native": not c["note"], "rtl": c["lang"] in RTL} for c in learners + natives]
    names = lambda items: "".join(f'<li><button type="button" data-clip="{c["name"]}" aria-pressed="false">{esc({"tuesday": "Tuesday"}.get(c["label"], c["label"] or LANG[c["lang"]]))}</button></li>' for c in items)
    body = f"""<h1>Samples</h1>
<div class="sampler">
<nav class="pick" aria-label="Recordings"><h2>Mispronounced words</h2><ul>{names(learners)}</ul><h2>Native speakers</h2><ul>{names(natives)}</ul></nav>
<div class="scored" role="region" aria-label="Result"><p class="p-top"><span class="p-who"></span><span>Sentence <b class="p-sum"></b>/100</span></p><div class="p-words"></div><p class="p-note"></p>
<div class="p-bar"><button class="sm-play" type="button" aria-label="Play or stop"><svg viewBox="0 0 24 24" aria-hidden="true"><path class="go" d="M8 5v14l11-7z"/><path class="stop" d="M7 7h10v10H7z"/></svg></button><div class="p-wave" aria-hidden="true"></div><a href="clips/{learners[0]["name"]}.json">JSON</a></div></div>
</div>
<p class="fine">These examples were picked by hand. The <a href="../benchmarks/">benchmarks</a> show how accurate Pronunciada is overall. Recordings: {links}, CC BY 4.0.</p>
<div class="own"><h2>Try your own voice</h2><a class="pill dark" href="{DEMO}">Open the demo</a></div>
<script type="application/json" id="clips">{json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")}</script>"""
    return shell(path="samples/", title="Samples: recordings with the score of every word and sound", active="samples", main_class="samples",
                 desc=f"Listen to {len(learners)} learners of English and Mandarin and native speakers of {len(natives)} languages, and see the score "
                      "Pronunciada gives every word and every sound.",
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
