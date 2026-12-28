"""The listening part: audio -> one row per 20 ms of log probabilities over the packaged sound list,
and the inner values that the scoring networks read.

Ciada (https://ciada.dev), the forced aligner this package is built on, does the listening with its
own speech model, unchanged. Its two outputs and the mel bands it computes go into two networks of
Pronunciada's own. The add-on (data/addon.onnx) goes on from Ciada's layers: a small correction, then the
later layers of the speech model of Pronunciada 1.6, whose first layers are the ones Ciada was built
from. The second opinion (data/second.onnx) is a smaller network that was taught apart from it and makes
other mistakes. Nothing is downloaded.

Frame timing: with T mel rows (10 ms, T = (num_samples + 80) // 160) there are T' = (T - 7) // 2 rows
(needs T >= 9). `frame_to_time(j)` = 0.02 j + 0.03 is the START of the 20 ms interval of row j, so a
span [s, e) of rows covers [frame_to_time(s), frame_to_time(e)).
"""
from __future__ import annotations

import functools
import os
import threading
import warnings
from importlib import resources

import numpy as np

from .ahead import Ahead
from .audio import fbank, load_audio
from .text.ipa import load_tokens

NON_SPEECH = 4                  # ids 0..3: <blk> <sos/eos> <unk> ▁
MIN_FBANK_FRAMES = 9            # the model needs >= 9 input rows to give one output row
# The speech model takes 1000 rows (20 s) at a time. A longer recording is heard in windows of 10 s with 2 s more on each side.
MAX_ROWS, WINDOW, CONTEXT = 1000, 500, 100
SILENCE_FEAT = float(np.log(np.finfo(np.float32).eps))   # log-mel value of digital silence

# Inner values by the name of the layer they stand for: (output of the add-on, first and last column, scale).
# enc0 and enc1 are Ciada's own layers, corrected by the add-on. The add-on gives the others.
LAYERS = {
    "enc0": ("layers", 0, 192, 1.05 / 32),
    "enc1": ("layers", 192, 448, 0.62 / 32),
    "enc2": ("deep", 0, 384, 1.0),
    "enc3": ("deep", 384, 896, 1.0),
    "enc4": ("deep", 896, 1280, 1.0),
    "enc5": ("layers", 448, 704, 0.094 / 32),
    "final": ("deep", 1280, 1792, 1.0),
}
USUAL_LAYERS = ("enc1", "enc3", "enc5", "final")
# The second opinion (data/second.onnx): a smaller network that was taught on Ciada's layers alone to name the sounds.
# Only the scoring networks read it (judge.py). Its values travel with the others under names that start with "second.".
SECOND = "second."
SECOND_LAYERS = {SECOND + k: LAYERS[k] for k in ("enc0", "enc1", "enc5")}
_REMOVED = "the {0} model was removed: Pronunciada now listens with Ciada and an add-on of its own, which come with the package"


def layers_for(layers) -> tuple[str, ...]:
    """Layer names of a selection: True = USUAL_LAYERS, "all" = every layer, or an iterable of names
    (USUAL_LAYERS are always included, since older inputs read them)."""
    if layers is True:
        return USUAL_LAYERS
    if layers == "all":
        return tuple(LAYERS)
    keys = set(layers) | set(USUAL_LAYERS)
    if keys - set(LAYERS):
        raise KeyError(f"no layer {sorted(keys - set(LAYERS))[0]!r}")
    return tuple(k for k in LAYERS if k in keys)


def check_precision(precision: str | None) -> None:
    """There is one model. The name of the old default is still accepted, the larger files are gone."""
    if precision in (None, "q4"):
        if precision:
            warnings.warn("precision= has no effect any more: there is one model", DeprecationWarning, stacklevel=3)
        return
    if precision in ("fp32", "fp16", "int8"):
        raise ValueError(_REMOVED.format(precision))
    raise ValueError(f"precision {precision!r}: there is one model, leave the argument out")


def __getattr__(name):
    if name == "ModelDownloadError":          # nothing is downloaded any more; a missing or damaged model file raises this
        from ciada.models import ModelError

        return ModelError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_LOCK = threading.Lock()


@functools.lru_cache(maxsize=2)
def _load(threads: int):
    from ciada import models

    addon = os.environ.get("PRONUNCIADA_ADDON")          # another add-on, for experiments
    data = addon or resources.files("pronunciada").joinpath("data/addon.onnx").read_bytes()
    return models.session(models.path("speech"), threads or None), models.session(data, threads or None)


@functools.lru_cache(maxsize=2)
def _load_second(threads: int):
    from ciada import models

    data = os.environ.get("PRONUNCIADA_SECOND")
    if data == "0":
        return None
    return models.session(data or resources.files("pronunciada").joinpath("data/second.onnx").read_bytes(), threads or None)


def sessions(threads: int | None = None):
    """(Ciada's speech model, the add-on), one pair in memory for all scorers with the same `threads`."""
    with _LOCK:
        return _load(int(threads or 0))


def second_session(threads: int | None = None):
    with _LOCK:
        return _load_second(int(threads or 0))


def windows(rows: int) -> list[tuple[int, int, int, int]]:
    """How a recording of `rows` output rows is heard: (first and last row heard, first and last row kept) of each window.
    The last window takes the rest when little is left."""
    out, at = [], 0
    while at < rows:
        end = rows if rows - at <= WINDOW + CONTEXT else at + WINDOW
        out.append((max(0, at - CONTEXT), min(rows, end + CONTEXT), at, end))
        at = end
    return out


class AcousticModel:
    frames_per_input = 2            # mel rows per output row
    fbank_shift = 0.01
    frame_shift = 0.02              # seconds per output row
    time_offset = 0.03              # start time of output row 0 (center at 0.04 s)

    def __init__(self, threads: int | None = None, embeddings=False, second: bool = False):
        self.ciada, self.addon = sessions(threads)
        self.second = second_session(threads) if second and embeddings else None
        self._ahead = (threads or os.cpu_count() or 1) > 1
        self.embeddings = bool(embeddings)
        self.layers = layers_for(embeddings) if embeddings else ()
        self.tokens = load_tokens()

    # ------------------------------------------------------------------ timing
    @staticmethod
    def num_output_frames(num_fbank_frames: int) -> int:
        return max((max(int(num_fbank_frames), MIN_FBANK_FRAMES) - 7) // 2, 0)

    def frame_to_time(self, t):
        """Start time (s) of output row t (works on scalars and arrays)."""
        if isinstance(t, (list, tuple)):
            t = np.asarray(t)
        return t * self.frame_shift + self.time_offset

    # ------------------------------------------------------------------ inference
    def _features(self, wav) -> np.ndarray:
        if not isinstance(wav, np.ndarray) or wav.dtype != np.float32 or wav.ndim != 1:
            wav = load_audio(wav)
        x = fbank(wav)
        if len(x) < MIN_FBANK_FRAMES:
            pad = np.full((MIN_FBANK_FRAMES - len(x), 80), SILENCE_FEAT, dtype=np.float32)
            x = np.concatenate([x.reshape(-1, 80), pad], axis=0)
        return x

    def _run(self, x: np.ndarray, layers=()):
        """(log-posteriors [T', 127], {layer: [T', C]}) of [T, 80] mel rows."""
        rows = self.num_output_frames(len(x))
        if rows <= MAX_ROWS:
            return self._hear(x, layers)
        lps, parts = [], []
        for a, b, first, last in windows(rows):
            lp, inner = self._hear(x[2 * a: 2 * b + 7], layers)
            lps.append(lp[first - a: last - a])
            parts.append({k: v[first - a: last - a] for k, v in inner.items()})
        return np.concatenate(lps), {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def _hear(self, x: np.ndarray, layers=()):
        """_run on at most MAX_ROWS output rows."""
        x = x[None].astype(np.float32)
        lp, inner = self.ciada.run(["log_probs", "layers"], {"x": x, "x_lens": np.array([x.shape[1]], np.int64)})
        names = ["log_probs"] + sorted({LAYERS[k][0] for k in layers})
        feeds = {"ciada_layers": inner, "ciada_log_probs": lp, "x": x}
        second = None
        if layers and self.second is not None:                    # on a second thread, beside the add-on
            second = Ahead(lambda: self.second.run(["log_probs", "layers"], feeds), start=self._ahead)
        got = dict(zip(names, self.addon.run(names, feeds)))
        n = self.num_output_frames(x.shape[1])
        out = {}
        for k in layers:
            name, a, b, scale = LAYERS[k]
            out[k] = got[name][0, :n, a:b].astype(np.float32) * np.float32(scale)
        if second is not None:
            lp2, inner2 = second()
            out[SECOND + "lp"] = lp2[0, :n].astype(np.float32, copy=False)
            for k, (_, a, b, scale) in SECOND_LAYERS.items():
                out[k] = inner2[0, :n, a:b].astype(np.float32) * np.float32(scale)
        return got["log_probs"][0, :n].astype(np.float32, copy=False), out

    def posteriors_from_features(self, x: np.ndarray, return_embeddings: bool = False):
        """[T', 127] log-posteriors; with return_embeddings also {layer: [T', C] float32}
        (None when the model was loaded without embeddings)."""
        lp, layers = self._run(x, self.layers if return_embeddings else ())
        if not return_embeddings:
            return lp
        return lp, (layers if self.embeddings else None)

    def posteriors(self, wav) -> np.ndarray:
        """[T', 127] float32 log-posteriors in packaged token order."""
        return self.posteriors_from_features(self._features(wav))

    # ------------------------------------------------------------------ decoding
    def greedy(self, lp: np.ndarray) -> list[tuple[str, int, int]]:
        return greedy_tokens(lp, self.tokens)


def greedy_tokens(lp: np.ndarray, tokens=None) -> list[tuple[str, int, int]]:
    """Collapsed greedy decode -> [(token, start_frame, end_frame_exclusive)]; ids 0-3 are
    non-speech."""
    tokens = tokens or load_tokens()
    if len(lp) == 0:
        return []
    ids = np.asarray(lp).argmax(-1)
    change = np.flatnonzero(np.diff(ids)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(ids)]])
    return [(tokens[ids[s]], int(s), int(e)) for s, e in zip(starts, ends) if ids[s] >= NON_SPEECH]
