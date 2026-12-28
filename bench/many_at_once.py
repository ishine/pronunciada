"""How fast pronunciada.score_many is on this machine.

    python -m bench.many_at_once [--workers 1,2,6,12] [--out results/tables/speed_many/DATE.json]

Scores all 2,500 test sentences of speechocean762 (2.4 hours) from their files with each number of workers. The clock
runs from the call to the last result, so it includes starting the processes and loading the models in them.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import time
from pathlib import Path


def machine() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def main() -> None:
    import soundfile as sf

    import pronunciada
    from bench.data import load

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", default="1,2,6,12")
    ap.add_argument("--limit", type=int, default=None, help="only the first recordings")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    items = [(str(r["audio"]), r["text"]) for r in load("speechocean762", split="test")[:a.limit]]
    audio = sum(sf.info(p).duration for p, _ in items)
    rows = []
    for w in map(int, a.workers.split(",")):
        part = items if w > 1 else items[:600]          # one at a time takes minutes otherwise
        seconds = audio if w > 1 else sum(sf.info(p).duration for p, _ in part)
        kw = {"threads": 1} if w == 1 else {}
        t = time.perf_counter()
        got = pronunciada.score_many(part, "en", workers=w, **kw)
        t = time.perf_counter() - t
        assert not any(isinstance(g, Exception) for g in got)
        rows.append({"workers": w, "recordings": len(part), "audio_s": round(seconds, 1), "seconds": round(t, 2),
                     "times_real_time": round(seconds / t, 1), "sum_of_scores": round(sum(g.prob for g in got), 6),
                     "largest_process_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN if w > 1 else resource.RUSAGE_SELF).ru_maxrss
                                                 / (1e6 if platform.system() == "Darwin" else 1e3))})
        print(json.dumps(rows[-1]), flush=True)
    doc = {"version": pronunciada.__version__, "machine": machine(), "date": time.strftime("%Y-%m-%d"), "runs": rows}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
