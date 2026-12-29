"""Many recordings at once, in several processes."""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Iterable

SHARE = 2       # recordings scored side by side in one process: as fast as a process for each, in little more than half the memory
CHUNK = 8       # recordings handed to a process at a time


def score_many(items: Iterable, lang: str = "en", strictness: float = 0.5, *, workers: int | None = None, **kw) -> list:
    """Score many recordings, `workers` of them at a time (default: one for each core, at most 16).

    items: (audio, text) pairs, or (audio, text, lang) to mix languages. Paths are best as audio, because arrays
        are copied to the other processes. `kw` goes to Scorer().
    Returns one result per item, in order: the SentenceResult that score() gives, or the exception that item
    raised. A bad file does not stop the rest. The results are without the evidence that rescore() and contrast()
    read (2 to 6 MB each), so that a long list fits in memory. Use Scorer.score() for those.

    Every process scores two recordings at a time and takes up to 0.6 GB. Call this under
    `if __name__ == "__main__":` in a script. With one worker the work is done in the calling process.
    """
    items = list(items)
    if workers is None:
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        workers = min(cores, 16)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    workers = min(workers, max(1, len(items) // 4))       # starting a process takes as long as a few recordings
    if workers == 1:
        return [_one(item, lang, strictness, kw) for item in items]

    import multiprocessing

    kw = {**kw, "threads": 1}
    processes = -(-workers // SHARE)
    # one language after the other, so that a process loads few of them
    order = sorted(range(len(items)), key=lambda k: str(items[k][2] if _tuple(items[k]) and len(items[k]) == 3 else lang))
    size = max(1, min(CHUNK, len(items) // (4 * processes)))
    chunks = [order[k:k + size] for k in range(0, len(order), size)]
    out: list = [None] * len(items)
    with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"), initializer=_leave_with_parent) as pool:
        jobs = [pool.submit(_several, [items[k] for k in chunk], lang, strictness, kw, min(SHARE, workers)) for chunk in chunks]
        try:
            for chunk, job in zip(chunks, jobs):
                for k, result in zip(chunk, job.result()):
                    out[k] = result
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return out


def _leave_with_parent() -> None:
    """In each process: end when the program that started it is gone. If that was stopped from outside, nobody else would end this one."""
    import multiprocessing
    import threading

    parent = multiprocessing.parent_process()

    def watch() -> None:
        parent.join()
        os._exit(1)

    if parent is not None:
        threading.Thread(target=watch, name="pronunciada-parent", daemon=True).start()


def _tuple(item) -> bool:
    return isinstance(item, (tuple, list))


_THREADS = None


def _several(items: list, lang, strictness, kw, share) -> list:
    """In one of the processes: a few recordings, `share` at a time."""
    global _THREADS
    if _THREADS is None:
        _THREADS = ThreadPoolExecutor(share)
    return list(_THREADS.map(lambda item: _portable(_one(item, lang, strictness, kw)), items))


def _one(item, lang, strictness, kw):
    from . import score

    try:
        if not _tuple(item) or not 2 <= len(item) <= 3:
            raise ValueError("each item must be (audio, text) or (audio, text, lang)")
        audio, text, *own = item
        result = score(audio, text, own[0] if own else lang, strictness, **kw)
        vars(result).pop("_pronunciada", None)
        return result
    except Exception as e:      # handed back in place of the result
        return e


def _portable(result):
    """An exception that would not survive the way to the calling process, as one that does."""
    if isinstance(result, Exception):
        try:
            pickle.loads(pickle.dumps(result))
        except Exception:
            return RuntimeError(f"{type(result).__name__}: {result}")
    return result
