"""Calibrators and the strictness rule (DESIGN section 4), numpy only.

Models are gradient-boosted trees trained offline (bench/calib, scikit-learn
HistGradientBoosting) and exported to compact .npz files; here they are evaluated by a small
vectorised tree walker. One file = one level (sound / word / sentence) = several heads sharing the
same input columns:

* ``reg*``  regression heads (sound: human 0-2 phone score; word: 0-10 accuracy; sentence: 0-10
  accuracy / fluency / prosodic / total)
* ``len``   P(lenient ok), ``str``  P(strict ok): boosted log-odds followed by a 1-D calibration
  map (Platt or isotonic, chosen on out-of-fold predictions by ECE).

Strictness s in [0, 1] (values outside extrapolate, clipped to [-0.5, 1.5]):

    logit P_s = (1 - s) * logit P_lenient + s * logit P_strict

P_strict <= P_lenient is enforced before blending, so P_s is non-increasing in s.
A per-language logit offset (``bias``, fitted on native FLEURS-train speech) is added to both
logits of the universal sound model.
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

P_CLIP = 1e-4
S_MIN, S_MAX = -0.5, 1.5


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), P_CLIP, 1 - P_CLIP)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-z))


def clip_strictness(s: float) -> float:
    try:
        s = float(s)
    except (TypeError, ValueError):
        raise ValueError(f"strictness must be a number from 0 to 1, got {s!r}") from None
    if s != s:                                   # NaN would make every probability NaN
        raise ValueError("strictness must be a number from 0 to 1, got NaN")
    return float(min(max(s, S_MIN), S_MAX))


def blend_logit(z_len, z_str, s: float):
    """Strictness rule in log-odds (inputs must already satisfy z_str <= z_len)."""
    s = clip_strictness(s)
    return (1.0 - s) * np.asarray(z_len, dtype=np.float64) + s * np.asarray(z_str, dtype=np.float64)


def blend(p_len, p_str, s: float):
    """P_s from P(lenient ok) and P(strict ok); enforces P_strict <= P_lenient first."""
    zl = logit(p_len)
    zs = np.minimum(logit(p_str), zl)
    return sigmoid(blend_logit(zl, zs, s))


# ----------------------------------------------------------------------------- trees

class TreeEnsemble:
    """Boosted trees: raw = baseline + sum_t leaf_t(x).

    Node arrays are concatenated over trees (children relative to the tree root): feature
    (-1 = leaf), threshold, left, right, value, missing_left, cat (index into bitsets, -1 =
    numeric split); `known` = per categorical column the codes seen in training (others are
    treated as missing). Split rule (as scikit-learn
    HistGradientBoosting): NaN -> missing_left; categorical -> left iff the integer code is in
    the node's bitset; numeric -> left iff x <= threshold."""

    def __init__(self, d: dict):
        self.feature = d["feature"].astype(np.int64)
        self.threshold = d["threshold"].astype(np.float64)
        self.value = d["value"].astype(np.float64)
        self.missing_left = d["missing_left"].astype(bool)
        self.cat = d["cat"].astype(np.int64)
        self.bitsets = d["bitsets"].astype(np.uint32).reshape(-1, 8)
        self.roots = d["roots"].astype(np.int64)
        self.baseline = float(d["baseline"])
        self.depth = int(d["depth"])
        # categorical columns: codes not seen in training are treated as missing
        self.known_cols = d.get("known_cols", np.zeros(0)).astype(np.int64)
        self.known = d.get("known", np.zeros((0, 8))).astype(np.uint32).reshape(-1, 8)
        codes = np.arange(256)
        self._seen = ((self.known[:, codes // 32] >> (codes % 32).astype(np.uint32)) & 1).astype(bool)
        # children are stored relative to their tree's root (int16) to keep the files small
        sizes = np.diff(np.r_[self.roots, len(self.feature)])
        base = np.repeat(self.roots, sizes)
        self.left = d["left"].astype(np.int64) + base
        self.right = d["right"].astype(np.int64) + base
        # leaves point to themselves so the walk can run a fixed number of steps
        leaf = self.feature < 0
        idx = np.arange(len(self.feature))
        self.left = np.where(leaf, idx, self.left)
        self.right = np.where(leaf, idx, self.right)
        self._f = np.maximum(self.feature, 0)
        self._forest = None

    @property
    def n_trees(self) -> int:
        return len(self.roots)

    def _mask_unknown(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        for k, j in enumerate(self.known_cols):
            x = X[:, j]
            ok = (x >= 0) & (x < 256)                    # NaN: neither
            seen = ok & self._seen[k][np.where(ok, x, 0).astype(np.int64)]
            X[~seen, j] = np.nan
        return X

    def raw_reference(self, X: np.ndarray) -> np.ndarray:
        """Straightforward node-by-node walk (reference for raw())."""
        X = self._mask_unknown(X)
        n = len(X)
        if n == 0 or self.n_trees == 0:
            return np.full(n, self.baseline)
        node = np.broadcast_to(self.roots, (n, self.n_trees)).copy()
        rows = np.arange(n)[:, None]
        for _ in range(self.depth):
            f = self._f[node]
            x = X[rows, f]
            nan = np.isnan(x)
            go_left = np.where(nan, self.missing_left[node], x <= self.threshold[node])
            c = self.cat[node]
            iscat = (c >= 0) & ~nan
            if iscat.any():
                xc = np.where(iscat, x, 0).astype(np.int64)
                word = self.bitsets[np.maximum(c, 0), np.clip(xc // 32, 0, 7)]
                inset = ((word >> (xc % 32).astype(np.uint32)) & 1).astype(bool) & (xc >= 0) & (xc < 256)
                go_left = np.where(iscat, inset, go_left)
            node = np.where(go_left, self.left[node], self.right[node])
        return self.baseline + self.value[node].sum(axis=1)

    def raw(self, X: np.ndarray) -> np.ndarray:
        """baseline + sum of the leaf values (sklearn HistGradientBoosting semantics)."""
        if self._forest is None:
            self._forest = Forest([self])
        return self._forest.raw(X)[0]


class Forest:
    """Several TreeEnsembles that read the same columns, walked together.

    Every tree is laid out as a complete binary tree of one depth, so a step of the walk is ``g = 2g + off + go_right``
    on slot indices, for all rows and trees at once, and every split asks whether a column is above a threshold.
    Missing values: a numeric split reads its own copy of the input, column j (NaN -> -inf: NaN goes left) or
    j + n_features (NaN -> +inf: NaN goes right). A categorical split reads a column that holds 0 or 1, whether the
    row's code goes right there; splits with the same set of codes share it. Shallow leaves get always-left splits."""

    def __init__(self, ensembles: list[TreeEnsemble]):
        self.ensembles = ensembles
        first = ensembles[0]
        if not all(np.array_equal(e.known_cols, first.known_cols) and np.array_equal(e.known, first.known)
                   for e in ensembles):
            raise ValueError("the ensembles were fitted on different categories")
        nf = self.n_features = max([int(e.feature.max()) + 1 for e in ensembles if len(e.feature)] + [1])
        self.depth = max([e.depth for e in ensembles] + [1])
        big = np.finfo(np.float64).max
        n_inner, n_leaf = 2 ** self.depth - 1, 2 ** self.depth
        codes = np.arange(256)
        columns, wanted = [], []                       # per ensemble: the column each inner node reads; categorical nodes
        for e in ensembles:
            inner = np.flatnonzero(e.feature >= 0)
            is_cat = e.cat[inner] >= 0
            columns.append(np.where(e.missing_left[inner], e.feature[inner], e.feature[inner] + nf))
            node = inner[is_cat]
            inset = ((e.bitsets[e.cat[node]][:, codes // 32] >> (codes % 32).astype(np.uint32)) & 1).astype(bool)
            goes_right = np.concatenate([~inset, ~e.missing_left[node][:, None]], axis=1)      # code 256: missing
            wanted.append((np.flatnonzero(is_cat), e.feature[node], goes_right))
        self.categorical = []                          # (input column, first and last + 1 of its 0/1 columns, [257, count])
        at = 2 * nf
        for f in sorted({int(f) for _, fs, _ in wanted for f in fs}):
            sets = np.concatenate([g[fs == f] for _, fs, g in wanted])
            kinds, which = np.unique(np.packbits(sets, axis=1), axis=0, return_inverse=True)
            table = np.unpackbits(kinds, axis=1, count=257).T.astype(np.float64)
            k = 0
            for c, (w, fs, _) in zip(columns, wanted):
                mine = w[fs == f]
                c[mine] = at + which.ravel()[k:k + len(mine)]
                k += len(mine)
            self.categorical.append((f, at, at + len(kinds), np.ascontiguousarray(table)))
            at += len(kinds)
        self.n_columns = at
        F, TH, LV = [], [], []
        for e, column in zip(ensembles, columns):
            T, N = e.n_trees, len(e.feature)
            tree = np.repeat(np.arange(T), np.diff(np.r_[e.roots, N]))
            level, pos = np.full(N, -1, dtype=np.int64), np.zeros(N, dtype=np.int64)
            cur = e.roots.copy()
            level[cur] = 0
            for d in range(self.depth):                # position of every node, level by level from the roots
                cur = cur[e.feature[cur] >= 0]
                for child, add in ((e.left[cur], 0), (e.right[cur], 1)):
                    level[child] = d + 1
                    pos[child] = 2 * pos[cur] + add
                cur = np.r_[e.left[cur], e.right[cur]]
            assert (level >= 0).all()
            f, th, lv = np.zeros((T, n_inner), np.int64), np.full((T, n_inner), np.inf), np.zeros((T, n_leaf))
            leaf = e.feature < 0
            lv[tree[leaf], pos[leaf] << (self.depth - level[leaf])] = e.value[leaf]
            inner = np.flatnonzero(~leaf)
            slot = (1 << level[inner]) - 1 + pos[inner]
            f[tree[inner], slot] = column
            th[tree[inner], slot] = np.where(e.cat[inner] >= 0, 0.5, np.where(
                e.missing_left[inner] | (e.threshold[inner] != np.inf), e.threshold[inner], big))
            F.append(f), TH.append(th), LV.append(lv)
        self._F, self._TH, self._LV = (np.concatenate(a).ravel() for a in (F, TH, LV))
        self.cut = np.cumsum([0] + [e.n_trees for e in ensembles])
        T = int(self.cut[-1])
        self._root = np.arange(T) * n_inner
        self._step = 1 - self._root                    # g' = 2g + (1 - root) + right
        self._leaf = np.arange(T) * n_leaf - n_inner - self._root

    def _inputs(self, X: np.ndarray) -> np.ndarray:
        nf = self.n_features
        num = X[:, :nf]
        nan = np.isnan(num)
        X2 = np.empty((len(X), self.n_columns))
        for a, missing in ((X2[:, :nf], -np.inf), (X2[:, nf:2 * nf], np.inf)):
            a[:] = num
            a[nan] = missing
        for f, a, b, table in self.categorical:
            c = X[:, f]
            X2[:, a:b] = table[np.where(np.isnan(c), 256, c).astype(np.int64)]
        return X2

    def raw(self, X: np.ndarray) -> list[np.ndarray]:
        """TreeEnsemble.raw of each ensemble."""
        n, T = len(X), int(self.cut[-1])
        if n == 0 or T == 0:
            return [np.full(n, e.baseline) for e in self.ensembles]
        X2 = self._inputs(self.ensembles[0]._mask_unknown(X)).ravel()
        base = np.repeat(np.arange(n) * self.n_columns, T)
        step = np.tile(self._step, n)
        g = np.tile(self._root, n)                     # one flat array of n x T walks, updated in place
        for _ in range(self.depth):
            f = self._F[g]
            f += base
            right = X2[f] > self._TH[g]
            g *= 2
            g += step
            g += right
        g += np.tile(self._leaf, n)
        v = self._LV[g].reshape(n, T)
        return [e.baseline + v[:, a:b].sum(axis=1) for e, a, b in zip(self.ensembles, self.cut, self.cut[1:])]


class CalibMap:
    """1-D map from boosted log-odds to a calibrated probability."""

    def __init__(self, kind: str, params: np.ndarray, xs: np.ndarray | None = None):
        self.kind = kind
        self.params = np.asarray(params, dtype=np.float64)
        self.xs = None if xs is None else np.asarray(xs, dtype=np.float64)

    def __call__(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if self.kind == "platt":
            a, b = self.params
            p = sigmoid(a * z + b)
        elif self.kind == "isotonic":
            p = np.interp(z, self.xs, self.params)
        else:                                   # "none"
            p = sigmoid(z)
        return np.clip(p, P_CLIP, 1 - P_CLIP)


class Head:
    def __init__(self, name: str, trees: TreeEnsemble, kind: str, calib: CalibMap | None,
                 clip: tuple[float, float] | None = None):
        self.name, self.trees, self.kind, self.calib, self.clip = name, trees, kind, calib, clip

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Regression heads: the prediction (clipped to the label range); probability heads: the
        calibrated probability."""
        return self.finish(self.trees.raw(X))

    def finish(self, r: np.ndarray) -> np.ndarray:
        """The output from the trees' sum."""
        if self.kind == "reg":
            return r if self.clip is None else np.clip(r, *self.clip)
        return self.calib(r)


class LevelModel:
    """All heads of one level + the input specification (numeric columns, categorical columns
    with their vocabularies)."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        self.meta = json.loads(bytes(arr.pop("meta")).decode("utf-8"))
        self.path = str(path)
        self.num: list[str] = self.meta["num"]
        self.cat: list[str] = self.meta["cat"]
        self.vocab: dict[str, list[str]] = self.meta.get("vocab", {})
        self.encoding: str = self.meta.get("encoding", "codes")
        self.heads: dict[str, Head] = {}
        self._forests: dict[tuple, Forest] = {}
        for name, h in self.meta["heads"].items():
            g = {k[len(name) + 1:]: v for k, v in arr.items() if k.startswith(name + "/")}
            trees = TreeEnsemble(g)
            cal = None
            if h["kind"] == "prob":
                c = h["calib"]
                cal = CalibMap(c["kind"], g.get("calib_y", np.array(c.get("params", []))),
                               g.get("calib_x"))
            self.heads[name] = Head(name, trees, h["kind"], cal, tuple(h["clip"]) if h.get("clip") else None)

    def matrix(self, t: dict) -> np.ndarray:
        from .features import matrix

        return matrix(t, self.num, self.cat, self.vocab, self.encoding)

    def predict(self, t: dict | None = None, X: np.ndarray | None = None,
                heads=None) -> dict[str, np.ndarray]:
        """{head: output} (all heads, or only `heads`); P(strict) is capped at P(lenient) when
        both are computed."""
        X = self.matrix(t) if X is None else X
        names = tuple(k for k in self.heads if heads is None or k in heads)
        forest = self._forests.get(names)
        if forest is None:                             # laid out when first asked for
            forest = self._forests[names] = Forest([self.heads[k].trees for k in names])
        out = {k: self.heads[k].finish(r) for k, r in zip(names, forest.raw(X))}
        if "len" in out and "str" in out:
            out["str"] = np.minimum(out["str"], out["len"])
        return out

    def logits(self, t: dict | None = None, X: np.ndarray | None = None,
               heads=None) -> dict[str, np.ndarray]:
        out = self.predict(t, X, heads)
        res = {k: v for k, v in out.items() if k not in ("len", "str")}
        if "len" in out:
            res["z_len"] = logit(out["len"])
        if "str" in out:
            res["z_str"] = np.minimum(logit(out["str"]), res.get("z_len", np.inf))
        return res


# ----------------------------------------------------------------------------- packaged models

def data_dir() -> Path:
    return Path(str(resources.files("pronunciada").joinpath("data/calib")))


@lru_cache(maxsize=None)
def load_level(name: str, directory: str | None = None) -> LevelModel:
    p = Path(directory) if directory else data_dir()
    return LevelModel(p / f"{name}.npz")


def load_projection(name: str, directory: str | None = None) -> dict | None:
    """Linear projection of pooled encoder activations shipped inside a level file (round-5
    sentence model): arrays proj/mu, proj/sd, proj/W, proj/b and meta["projection"] =
    {"names": [...], "layers": [...]}. None when the file has none."""
    p = (Path(directory) if directory else data_dir()) / f"{name}.npz"
    with np.load(p, allow_pickle=False) as z:
        if "proj/W" not in z.files:
            return None
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))["projection"]
        return {"names": list(meta["names"]), "layers": list(meta["layers"]),
                **{k: z[f"proj/{k}"].astype(np.float64) for k in ("mu", "sd", "W", "b")}}


def load_linear(name: str, directory: str | None = None) -> dict | None:
    """Ridge heads blended with the trees (round-5 sentence model): arrays lin/med, lin/lo,
    lin/hi, lin/mu, lin/sd, lin/W, lin/b and meta["linear_blend"] = {"heads", "tree_weight": w}.
    a = clip(x with NaN -> med, lo, hi);  output = clip(w * trees + (1 - w) * ((a - mu) / sd) @ W + b, 0, 10)."""
    p = (Path(directory) if directory else data_dir()) / f"{name}.npz"
    with np.load(p, allow_pickle=False) as z:
        if "lin/W" not in z.files:
            return None
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))["linear_blend"]
        return {"heads": list(meta["heads"]), "w": float(meta["tree_weight"]),
                **{k: z[f"lin/{k}"].astype(np.float64) for k in ("med", "lo", "hi", "mu", "sd", "W", "b")}}


def apply_linear_blend(lin: dict | None, X: np.ndarray, out: dict) -> dict:
    """Blend the regression outputs `out` (already clipped trees) with the ridge heads."""
    if lin is None:
        return out
    A = np.clip(np.where(np.isnan(X), lin["med"], X), lin["lo"], lin["hi"])
    z = ((A - lin["mu"]) / lin["sd"]) @ lin["W"] + lin["b"]
    out = dict(out)
    for j, h in enumerate(lin["heads"]):
        out[h] = np.clip(lin["w"] * np.asarray(out[h], dtype=np.float64) + (1 - lin["w"]) * z[:, j], 0.0, 10.0)
    return out


@lru_cache(maxsize=None)
def config(directory: str | None = None) -> dict:
    """pronunciada/data/calib/config.json: which sound model each language uses and its bias."""
    p = (Path(directory) if directory else data_dir()) / "config.json"
    return json.loads(p.read_text(encoding="utf-8"))


def sound_model_for(lang: str, directory: str | None = None) -> tuple[str, float]:
    """(sound model name, logit bias) shipped for `lang`."""
    c = config(directory)
    m = c.get("sound_model", {}).get(lang, c["universal_sound_model"])
    b = 0.0 if m != c["universal_sound_model"] else float(c.get("bias", {}).get(lang, 0.0))
    return m, b


# ----------------------------------------------------------------------------- export helper

def save_level(path: str | Path, num: list[str], cat: list[str], vocab: dict, heads: dict,
               extra_meta: dict | None = None, encoding: str = "mixed") -> None:
    """heads: {name: {"kind": "reg"|"prob", "trees": {array dict}, "clip": (lo, hi) | None,
    "calib": {"kind": "platt"|"isotonic"|"none", "params": [...], "x": [...]}}}"""
    arrays = {}
    meta = {"num": list(num), "cat": list(cat), "vocab": vocab, "encoding": encoding, "heads": {},
            **(extra_meta or {})}
    for name, h in heads.items():
        for k, v in h["trees"].items():
            arrays[f"{name}/{k}"] = np.asarray(v)
        m = {"kind": h["kind"], "n_trees": int(len(h["trees"]["roots"])),
             "depth": int(h["trees"]["depth"])}
        if h.get("clip") is not None:
            m["clip"] = [float(h["clip"][0]), float(h["clip"][1])]
        if h["kind"] == "prob":
            c = h["calib"]
            m["calib"] = {"kind": c["kind"]}
            if c["kind"] == "platt":
                m["calib"]["params"] = [float(x) for x in c["params"]]
            elif c["kind"] == "isotonic":
                arrays[f"{name}/calib_x"] = np.asarray(c["x"], dtype=np.float32)
                arrays[f"{name}/calib_y"] = np.asarray(c["params"], dtype=np.float32)
        meta["heads"][name] = m
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(path, **arrays)


# ----------------------------------------------------------------------------- contrast caps (round 16)

CAP_FEATS = ("llr_sub", "log_ratio_comp", "z_llr_sub", "peak_post", "comp_mean", "can_mean")


@lru_cache(maxsize=None)
def _caps_file(directory: str | None) -> dict:
    p = (Path(directory) if directory else data_dir()) / "contrast_caps.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def contrast_caps(lang: str, directory: str | None = None) -> list[dict]:
    """[{members, gate, coef, b, offset}] for the contrast classes adopted in `lang` (round 16,
    bench/calib/contrast_fix.py): a small logistic on the raw evidence of one sound, applied as a
    cap on its shown log-odds only when the expected sound is a member of the class and the top
    competing token is its contrast partner (e.g. expected p, competitor ʰ)."""
    import os

    if os.environ.get("PRONUNCIADA_CONTRAST_CAPS", "1") == "0":     # before / after comparisons
        return []
    c = _caps_file(directory)
    out = []
    for cls, off in c.get("langs", {}).get(lang, {}).items():
        m = c["classes"][cls]
        out.append({"class": cls, "members": set(m["members"][lang]), "gate": m["gate"],
                    "coef": np.asarray(m["coef"], np.float64), "b": float(m["b"]), "offset": float(off)})
    return out


def contrast_cap_z(caps: list[dict], tab: dict) -> np.ndarray:
    """Per sound, the lowest round-16 cap log-odds among the caps that fire (NaN where none)."""
    n = len(tab["phone"])
    out = np.full(n, np.nan)
    if not caps or not n:
        return out
    X = np.column_stack([np.clip(np.nan_to_num(np.asarray(tab[k], np.float64), nan=0.0, posinf=30.0, neginf=-30.0),
                                 -30.0, 30.0) for k in CAP_FEATS])
    phone, comp = list(tab["phone"]), list(tab["comp_tok"])
    for c in caps:
        g = c["gate"]
        fire = np.array([phone[i] in c["members"] and comp[i] in g.get(phone[i], g.get("*", ()))
                         for i in range(n)], bool)
        if fire.any():
            z2 = X[fire] @ c["coef"] + c["b"] + c["offset"]
            cur = out[fire]
            out[fire] = np.where(np.isfinite(cur), np.minimum(cur, z2), z2)
    return out


def apply_contrast_caps(caps: list[dict], tab: dict, zl: np.ndarray, zs: np.ndarray):
    """Shown sound log-odds with the contrast caps applied (zl, zs; unchanged where no cap fires)."""
    if not caps:
        return zl, zs
    n = len(zl)
    X = np.column_stack([np.clip(np.nan_to_num(np.asarray(tab[k], np.float64), nan=0.0, posinf=30.0, neginf=-30.0),
                                 -30.0, 30.0) for k in CAP_FEATS])
    phone, comp = list(tab["phone"]), list(tab["comp_tok"])
    zl, zs = np.array(zl, np.float64), np.array(zs, np.float64)
    for c in caps:
        g = c["gate"]
        fire = np.array([phone[i] in c["members"] and comp[i] in g.get(phone[i], g.get("*", ()))
                         for i in range(n)], bool)
        if fire.any():
            z2 = X[fire] @ c["coef"] + c["b"] + c["offset"]
            zl[fire] = np.minimum(zl[fire], z2)
            zs[fire] = np.minimum(zs[fire], z2)
    return zl, zs
