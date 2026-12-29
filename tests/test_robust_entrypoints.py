"""The server, the command line and the integrations under input that once broke them."""
import html
import http.client
import io
import json
import os
import re
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pytest

from pronunciada import server as S
from pronunciada.text import normalize_lang

ROOT = Path(__file__).resolve().parent.parent


def _wav(seconds=0.5):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(np.zeros(int(seconds * 16000), np.int16).tobytes())
    return b.getvalue()


class _Echo:
    seen: list = []

    def score(self, audio, text, strictness=0.5):
        _Echo.seen.append(text)
        raise ValueError("echo")


@pytest.fixture
def port():
    httpd = S.make_server("127.0.0.1", 0, scorer_factory=lambda lang: _Echo())
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _Echo.seen = []
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _post(port, target: bytes, body=None, ctype="audio/wav"):
    body = _wav() if body is None else body
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c._validate_path = lambda url: None                    # a client that does not escape its letters
    c._encode_request = lambda r: r.encode("latin-1")
    c.request("POST", target.decode("latin-1"), body, {"Content-Type": ctype})
    r = c.getresponse()
    return r.status, json.loads(r.read())


@pytest.mark.parametrize("text", ["forêt", "à", "你好", "день"])
def test_letters_in_the_address_may_be_escaped_or_not(port, text):
    _post(port, f"/v1/score?lang=en&text={text}".encode())
    _post(port, f"/v1/score?lang=en&text={urllib.parse.quote(text)}".encode())
    assert _Echo.seen == [text, text]


def test_many_clients_at_once_are_all_answered(port):
    got = []

    def one():
        got.append(_post(port, b"/v1/score?lang=en&text=hi")[0])
    ts = [threading.Thread(target=one) for _ in range(48)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert got == [422] * 48


def test_a_recording_over_the_limit_is_the_callers_mistake(port):
    status, d = _post(port, b"/v1/score?lang=en&text=hi", _wav(121))
    assert status == 400 and "the limit is 120 s" in d["error"] and not _Echo.seen


def test_an_unknown_character_set_in_a_form(port):
    b = "b0und"
    body = (f'--{b}\r\nContent-Disposition: form-data; name="text"\r\nContent-Type: text/plain; charset=klingon\r\n\r\nhi\r\n'
            f"--{b}--\r\n").encode()
    status, d = _post(port, b"/v1/score?lang=en", body, f"multipart/form-data; boundary={b}")
    assert status == 400 and "character set" in d["error"]


@pytest.mark.parametrize("code,lang", [("zh-Hans-CN", "zh"), ("zh-Hant-TW", "zh"), ("pt_BR", "pt"), ("es-419", "es"), ("EN-us", "en")])
def test_language_codes(code, lang):
    assert normalize_lang(code) == lang


@pytest.mark.parametrize("code", ["zh-HK", "zh-Hant-HK", "zh_hant_hk", "yue", "", "xx-HK"])
def test_language_codes_refused(code):
    with pytest.raises(ValueError):
        normalize_lang(code)


@pytest.mark.parametrize("value", ["inf", "nan", "0", "-1", "x"])
def test_max_mb_is_a_size(value):
    from pronunciada.__main__ import _parser

    with pytest.raises(SystemExit):
        _parser().parse_args(["serve", "--max-mb", value])


def test_output_with_ipa_into_an_old_character_set():
    code = "import sys; from pronunciada.__main__ import _utf8; _utf8(); print('ʃə 你好')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=ROOT,
                       env={**__import__("os").environ, "PYTHONIOENCODING": "cp1252"})
    assert r.returncode == 0 and r.stdout.decode("utf-8").strip() == "ʃə 你好"


def test_the_text_server_reads_every_language():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import text_targets_server as T
    finally:
        sys.path.pop(0)
    from pronunciada.text.base import LANGS, RULES

    assert set(T.langs()) == {*LANGS, *RULES}


@pytest.mark.parametrize("field,text", [
    ("この 表記[ひょうき]は 正[ただ]しい", "この表記は正しい"), ("お 母[かあ]さん", "お母さん"), ("食べる[たべる;h]", "食べる"),
    ("see [1] and [note]", "see [1] and [note]"), ("漢字[note]", "漢字[note]"), ("a&nbsp;b<br>c [sound:x.mp3]", "a b c")])
def test_anki_reads_a_word_with_furigana_once(field, text):
    src = (ROOT / "integrations/anki-pronunciada/pronunciada_anki/__init__.py").read_text(encoding="utf-8")
    ns = {"re": re, "html": html}
    exec(src[src.index("# a reading in kana"):src.index("def card_text")], ns)  # noqa: S102  (Anki itself is not installed here)
    assert ns["clean"](field) == text


def test_the_server_listens_on_ipv6():
    import socket

    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
    except OSError:
        pytest.skip("no IPv6 here")
    httpd = S.make_server("::1", 0, scorer_factory=lambda lang: _Echo())
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://[::1]:{httpd.server_address[1]}/healthz", timeout=20) as r:
            assert r.status == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_an_empty_file_and_a_pipe(tmp_path, capsys):
    from pronunciada.__main__ import main
    from pronunciada.audio import AudioError, load_audio

    (tmp_path / "empty.wav").write_bytes(b"")
    with pytest.raises(AudioError, match="0 bytes"):
        load_audio(tmp_path / "empty.wav")
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "pipe")
        threading.Thread(target=lambda: (tmp_path / "pipe").write_bytes(b"no audio"), daemon=True).start()
        assert main(["check", str(tmp_path / "pipe"), "hello"]) == 2
        assert "not found" not in capsys.readouterr().err


def test_one_item_of_many_without_a_language():
    from pronunciada import score_many

    clip = np.zeros(1600, np.float32)
    items = [(clip, "hello", "en"), (clip, "hello")] * 4
    results = score_many(items, lang=None, workers=2)
    assert len(results) == 8 and all(isinstance(r, Exception) for r in results[1::2])
