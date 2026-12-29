"""score_many: many recordings at once give what score() gives one at a time."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

import pronunciada
from pronunciada.audio import AudioError


def clip(k):
    rng = np.random.default_rng(k)
    return (0.05 * rng.normal(size=16000 + 800 * k)).astype(np.float32)


def test_same_as_one_at_a_time_in_order():
    items = [(clip(k), "good morning") if k % 3 else (clip(k), "buenos días", "es") for k in range(9)]
    items[4] = ("no such file.wav", "hello")
    items[5] = ("only one",)
    got = pronunciada.score_many(items, workers=2)
    assert len(got) == 9
    assert isinstance(got[4], Exception) and isinstance(got[5], ValueError)
    for item, g in zip(items, got):
        if isinstance(g, Exception):
            continue
        one = pronunciada.score(item[0], item[1], *(item[2:] or ("en",)))
        assert g.prob == pytest.approx(one.prob, abs=1e-4)
        assert [w.text for w in g.words] == [w.text for w in one.words]


def test_few_recordings_stay_in_this_process(monkeypatch):
    from pronunciada import many

    monkeypatch.setattr(many, "ProcessPoolExecutor", None)
    assert pronunciada.score_many([]) == []
    (a,) = pronunciada.score_many([(clip(1), "good morning")])
    assert a.words[0].text == "good"


def test_results_are_small():
    import pickle

    (a,) = pronunciada.score_many([(clip(1), "good morning")])
    assert len(pickle.dumps(a)) < 50_000
    with pytest.raises(ValueError):
        a.contrast(0, 0)


def test_workers_must_be_positive():
    with pytest.raises(ValueError):
        pronunciada.score_many([], workers=0)


@pytest.mark.skipif(os.name == "nt", reason="looks a process up the POSIX way")
def test_helpers_end_when_the_program_is_killed(tmp_path):
    script = tmp_path / "job.py"
    script.write_text(
        "import multiprocessing, os, time\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from pronunciada.many import _leave_with_parent\n"
        "if __name__ == '__main__':\n"
        "    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'), initializer=_leave_with_parent) as pool:\n"
        "        print(pool.submit(os.getpid).result(), flush=True)\n"
        "        pool.submit(time.sleep, 60).result()\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    with subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env) as job:
        helper = int(job.stdout.readline())
        job.kill()
    for _ in range(100):
        try:
            os.kill(helper, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(helper, 9)
    pytest.fail("the helper outlived the program that started it")
