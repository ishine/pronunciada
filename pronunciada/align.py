"""Lattice CTC forward / Viterbi and per-sound evidence (DESIGN section 2).

Two implementations of the same quantities:

* ``exact=True`` builds all 2N+1 lattices (canonical, wildcard-i, deleted-i) explicitly and runs
  one batched log-domain forward pass over their block-diagonal union (reference implementation).
* default (fast): one scaled forward pass alpha and one backward pass beta on the canonical
  lattice. A variant that differs from the canonical lattice only in slot i shares every state
  left of slot i (same alpha) and right of slot i (same beta), so its total is obtained by
  "stitching": del_i = sum over bypass arcs (p -> q) and frames t of alpha[t-1,p] w em[t,q]
  beta[t,q]; wild_i additionally runs slot i's small wildcard-chain recursion over all frames,
  fed by alpha and drained into beta. The local window is therefore just slot i's own states
  over the full utterance, which makes the stitching exact (no time-window approximation).
  The only difference to the exact pass is floating point (scaled probabilities vs log domain);
  a slot whose stitched value underflows is recomputed with the exact pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .lattice import (BLANK, WILD, Lattice, Slot, build_lattice, concat_lattices, slot_arcs,
                      slots_from_reference, wild_chains, wild_slot)

NEG_INF = -np.inf
LOG_FLOOR = -1.0e6          # finite stand-in for log(0) in returned evidence
IMPOSSIBLE_LLR = -1.0e3     # llr reported for every slot when the canonical lattice cannot fit


@dataclass
class SlotEvidence:
    llr_sub: float        # L_can - L_wild_i  (<= 0)
    llr_del: float        # L_can - L_del_i
    start_frame: int      # Viterbi span on the canonical lattice (end exclusive); zero-length if dropped
    end_frame: int
    alt_index: int        # 0 canonical, k>0 = k-th entry of RefPhone.alts, -1 dropped via empty alt
    peak_post: float      # max over span frames of the posterior of the chosen alternative's first token
    heard: str            # collapsed greedy non-blank tokens overlapping the span ("" if none)
    n_frames: int


@dataclass
class Evidence:
    slots: list[SlotEvidence]
    L_can: float
    n_frames: int
    frame_shift: float
    free_tokens: list[tuple[str, int, int]] = field(default_factory=list)
    # round 19 (insertion=True): L_can - L(an extra sound between slot i and i + 1), <= 0; NaN for
    # the last slot or when not computed
    llr_ins: np.ndarray | None = None


# --------------------------------------------------------------------------- emissions

def emission_table(lp: np.ndarray) -> np.ndarray:
    """[T, V+2] float64 log emissions: columns 0..V-1 = tokens, V = blank, V+1 = wildcard."""
    lp = np.asarray(lp, dtype=np.float64)
    T, V = lp.shape
    tab = np.empty((T, V + 2))
    tab[:, :V] = lp
    tab[:, V] = np.logaddexp(lp[:, 0], lp[:, 3])
    # log(1 - p_blank) computed stably as log-sum-exp of every non-blank column; clipped.
    nb = lp[:, [1, 2] + list(range(4, V))]
    m = nb.max(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        wild = (m + np.log(np.exp(nb - m).sum(axis=1, keepdims=True)))[:, 0]
    tab[:, V + 1] = np.maximum(wild, -50.0)
    return tab


def _cols(lab: np.ndarray, V: int) -> np.ndarray:
    return np.where(lab == BLANK, V, np.where(lab == WILD, V + 1, lab))


# --------------------------------------------------------------------------- exact (log domain)

def _padded_preds(lat: Lattice) -> tuple[np.ndarray, np.ndarray]:
    """[S, K+1] predecessor indices (column 0 = self) and log weights; pad -> dummy state S."""
    S = lat.n_states
    order = np.argsort(lat.dst, kind="stable")
    d, s, w = lat.dst[order], lat.src[order], lat.w[order]
    counts = np.bincount(d, minlength=S)
    K = int(counts.max()) if len(d) else 0
    P = np.full((S, K + 1), S, dtype=np.int64)
    W = np.full((S, K + 1), NEG_INF)
    P[:, 0] = np.arange(S)
    W[:, 0] = 0.0
    if len(d):
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        pos = np.arange(len(d)) - starts[d] + 1
        P[d, pos] = s
        W[d, pos] = w
    return P, W


def _lse_rows(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1)
    mm = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return mm + np.log(np.exp(x - mm[:, None]).sum(axis=1))


def forward_log(lat: Lattice, tab: np.ndarray, blocks: np.ndarray | None = None) -> np.ndarray:
    """Full-sum log score of each block (offsets `blocks`, default one block)."""
    T = len(tab)
    S = lat.n_states
    if blocks is None:
        blocks = np.array([0, S])
    if T == 0:
        return np.full(len(blocks) - 1, NEG_INF)
    cols = _cols(lat.lab, tab.shape[1] - 2)       # emissions are looked up frame by frame: a [T, S] table
    P, W = _padded_preds(lat)                     # of them is what ran out of memory on long references
    a = np.append(lat.init + tab[0, cols], NEG_INF)
    for t in range(1, T):
        a[:S] = _lse_rows(a[P] + W) + tab[t, cols]
    x = a[:S] + lat.fin
    out = np.empty(len(blocks) - 1)
    for b in range(len(blocks) - 1):
        seg = x[blocks[b]:blocks[b + 1]]
        m = seg.max() if len(seg) else NEG_INF
        out[b] = NEG_INF if not np.isfinite(m) else m + np.log(np.exp(seg - m).sum())
    return out


EXACT_STATES = 60_000      # states scored together by exact_scores (bounds its memory)


def exact_scores(slots: list[Slot], tab: np.ndarray, which: list[int] | None = None):
    """(L_can, L_wild[N], L_del[N]) by explicit lattices; `which` restricts the slot variants."""
    n = len(slots)
    which = list(range(n)) if which is None else which
    L_wild = np.full(n, np.nan)
    L_del = np.full(n, np.nan)
    base = build_lattice(slots)
    L_can = forward_log(base, tab)[0]
    # The variants are scored a few at a time. All of them in one lattice is (slots) x (whole
    # lattice) states, which reached millions of states and tens of gigabytes when most slots of
    # a long reference needed the re-check (a transcript with words that were never spoken).
    per = max(1, EXACT_STATES // (2 * max(base.n_states, 1)))
    for k in range(0, len(which), per):
        part = which[k:k + per]
        lats = []
        for i in part:
            lats.append(build_lattice(slots[:i] + [wild_slot(slots[i])] + slots[i + 1:]))
            lats.append(build_lattice(slots[:i] + slots[i + 1:]))
        big, offs = concat_lattices(lats)
        L = forward_log(big, tab, offs)
        L_wild[part] = L[0::2]
        L_del[part] = L[1::2]
    return L_can, L_wild, L_del


# --------------------------------------------------------------------------- fast (scaled)

def _reach_masks(lat: Lattice, T: int, slack: int):
    """Boolean [T, S] masks: (can still reach END from s at t, can have reached s from START by t),
    each loosened by `slack` frames so they also hold for every single-slot variant lattice.
    Zeroing hopeless states keeps the scaled forward/backward from normalising on them (which
    would underflow the useful mass when the reference is long for the audio)."""
    S = lat.n_states
    big = 1 << 30
    d0 = np.where(np.isfinite(lat.init), 1, big)
    d1 = np.where(np.isfinite(lat.fin), 0, big)
    o = np.argsort(lat.dst, kind="stable")
    for a, b in zip(lat.src[o].tolist(), lat.dst[o].tolist()):     # indices are topological
        if d0[a] + 1 < d0[b]:
            d0[b] = d0[a] + 1
    o = np.argsort(-lat.src, kind="stable")
    for a, b in zip(lat.src[o].tolist(), lat.dst[o].tolist()):
        if d1[b] + 1 < d1[a]:
            d1[a] = d1[b] + 1
    t = np.arange(T)[:, None]
    m_end = (T - 1 - t) >= (d1[None, :] - slack)
    m_start = t >= (d0[None, :] - 1 - slack)
    min_len = int(np.min(np.where(np.isfinite(lat.init), d1 + 1, big)))
    return m_end, m_start, min_len


def _forward_backward(lat: Lattice, em: np.ndarray, em_b: np.ndarray | None = None):
    """Scaled forward/backward in the probability domain.
    alpha[t] = ahat[t] * exp(A[t]),  beta[t] = bhat[t] * exp(B[t]).  Returns None if impossible."""
    return _forward_backwards(lat, em[None], (em if em_b is None else em_b)[None])[0]


def _forward_backwards(lat: Lattice, em: np.ndarray, em_b: np.ndarray) -> list:
    """_forward_backward for several emission tables [B, T, S] on one lattice. Forward and backward passes of all of
    them go in one loop over the frames, a row each: the lattice is small and most of a step is the calls themselves,
    so four rows take little longer than one. The same numbers."""
    B_, T, S = em.shape
    fwd, bwd = slice(0, B_), slice(B_, 2 * B_)
    shift = (np.arange(2 * B_) * S)[:, None]
    src = (np.concatenate([np.tile(lat.src, (B_, 1)), np.tile(lat.dst, (B_, 1))]) + shift).ravel()
    dst = (np.concatenate([np.tile(lat.dst, (B_, 1)), np.tile(lat.src, (B_, 1))]) + shift).ravel()
    w = np.tile(np.exp(lat.w), 2 * B_)
    fin = np.exp(lat.fin)
    # forward: (x + arcs) * e, normalized. backward: x + arcs, normalized, then * e for the next step
    first = np.ones((T, 2 * B_, S))
    then = np.ones((T, 2 * B_, S))
    first[:, fwd] = em.transpose(1, 0, 2)
    then[:, bwd] = em_b.transpose(1, 0, 2)[::-1]
    rows = np.empty((T, 2 * B_, S))          # backward rows in the order they are worked out
    c = np.ones((T, 2 * B_))
    size = 2 * B_ * S
    with np.errstate(divide="ignore", invalid="ignore"):
        rows[0, fwd], rows[0, bwd] = np.exp(lat.init) * em[:, 0], fin
        c[0, fwd] = rows[0, fwd].sum(axis=1)
        rows[0] /= c[0][:, None]
        x = rows[0] * then[0]
        for t in range(1, T):
            y = np.bincount(dst, weights=x.ravel()[src] * w, minlength=size).reshape(2 * B_, S)
            y = y + x
            y *= first[t]
            y.sum(axis=1, out=c[t])
            np.divide(y, c[t][:, None], out=rows[t])
            np.multiply(rows[t], then[t], out=x)
        logs = np.cumsum(np.log(c), axis=0)
        z = (rows[-1, fwd] * fin).sum(axis=1)
        L_can = logs[-1, fwd] + np.log(z)
    fits = (c[:, fwd] > 0).all(axis=0) & (z > 0)
    return [(rows[:, k], logs[:, k], rows[::-1, B_ + k], logs[::-1, B_ + k], L_can[k]) if fits[k] else None
            for k in range(B_)]


def _forward_backward_log(lat: Lattice, E_f: np.ndarray, E_b: np.ndarray):
    """Log-domain forward/backward: the same quantities as _forward_backward with all scales 0.
    Slower, but it cannot underflow. The scaled version loses the paths through a frame when the
    forward and the backward mass sit on states far apart there, which is what happens when the
    reference has many words that are not in the audio."""
    T, S = E_f.shape
    P, W = _padded_preds(lat)
    la = np.empty((T, S))
    a = np.append(lat.init + E_f[0], NEG_INF)
    la[0] = a[:S]
    for t in range(1, T):
        a[:S] = _lse_rows(a[P] + W) + E_f[t]
        la[t] = a[:S]
    with np.errstate(divide="ignore"):
        x = la[-1] + lat.fin
        m = x.max()
        if not np.isfinite(m):
            return None
        L_can = m + np.log(np.exp(x - m).sum())
    # successors, padded the same way (column 0 = self)
    order = np.argsort(lat.src, kind="stable")
    sr, ds, ww = lat.src[order], lat.dst[order], lat.w[order]
    counts = np.bincount(sr, minlength=S)
    K = int(counts.max()) if len(sr) else 0
    Q = np.full((S, K + 1), S, dtype=np.int64)
    V = np.full((S, K + 1), NEG_INF)
    Q[:, 0] = np.arange(S)
    V[:, 0] = 0.0
    if len(sr):
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        pos = np.arange(len(sr)) - starts[sr] + 1
        Q[sr, pos] = ds
        V[sr, pos] = ww
    lb = np.empty((T, S))
    lb[-1] = lat.fin
    g = np.full(S + 1, NEG_INF)
    for t in range(T - 1, 0, -1):
        g[:S] = lb[t] + E_b[t]
        lb[t - 1] = _lse_rows(g[Q] + V)
    return la, np.zeros(T), lb, np.zeros(T), L_can


def _group_lse(vals: np.ndarray, groups: np.ndarray, n: int) -> np.ndarray:
    """_group_sum for logs."""
    starts = np.searchsorted(groups, np.arange(n))
    return np.logaddexp.reduceat(vals, starts, axis=1)


def _group_sum(vals: np.ndarray, groups: np.ndarray, n: int) -> np.ndarray:
    """Sum columns of vals [R, M] into n groups (groups sorted, every group non-empty)."""
    starts = np.searchsorted(groups, np.arange(n))
    return np.add.reduceat(vals, starts, axis=1)


def _tables(slots: list[Slot], lat: Lattice, tabs: list[np.ndarray]):
    """What _fast_scores needs of each table, or None where the reference cannot fit the recording."""
    T = len(tabs[0])
    slack = 2 * max([len(a[0]) for sl in slots for a in sl.alts] + [1]) + 2
    m_end, m_start, min_len = _reach_masks(lat, T, slack)
    if min_len > T:              # canonical lattice cannot fit: nothing to stitch
        return None
    em = np.exp(np.stack([tab[:, _cols(lat.lab, tab.shape[1] - 2)] for tab in tabs]))
    em_b = em * m_start
    return m_end, m_start, em_b, _forward_backwards(lat, em * m_end, em_b)


def _fast_scores(slots: list[Slot], lat: Lattice, tab: np.ndarray, insertion: bool = False,
                 log: bool = False, ready=None, which: int = 0):
    """`log=True` does the same sums in the log domain (see _forward_backward_log). ready, which: the result of
    _tables for several recordings, and the one asked for."""
    n = len(slots)
    T = len(tab)
    V = tab.shape[1] - 2
    ready = ready or _tables(slots, lat, [tab])
    if ready is None:
        return NEG_INF, np.full(n, np.nan), np.full(n, np.nan)
    m_end, m_start, em_b, fbs = ready
    if log:
        with np.errstate(divide="ignore"):
            E = tab[:, _cols(lat.lab, V)]
            E_b = E + np.log(m_start)
            fb = _forward_backward_log(lat, E + np.log(m_end), E_b)
    else:
        fb = fbs[which]
    if fb is None:
        return None
    ahat, A, bhat, B, L_can = fb
    em = em_b[which]
    if n == 0:
        return L_can, np.zeros(0), np.zeros(0)
    S = lat.n_states
    ar = slot_arcs(slots, lat)

    # augmented tables, row r: alpha row = time r-1 (row 0 = START), em*beta row = time r
    # (row T = END). Column S = START, S+1 = END, S+2 = always-zero dummy.
    # (log mode: the same tables hold logs, and "zero" is -inf)
    alpha_aug = np.full((T + 1, S + 3), NEG_INF) if log else np.zeros((T + 1, S + 3))
    alpha_aug[1:, :S] = ahat
    alpha_aug[0, S] = 0.0 if log else 1.0
    A_aug = np.concatenate([[0.0], A])                # scale of alpha_aug rows
    eb_aug = np.full((T + 1, S + 3), NEG_INF) if log else np.zeros((T + 1, S + 3))
    eb_aug[:T, :S] = E_b + bhat if log else em * bhat
    eb_aug[T, S + 1] = 0.0 if log else 1.0
    B_aug = np.concatenate([B, [0.0]])                # scale of eb_aug rows
    DUMMY = S + 2
    sl = np.arange(n)

    def with_dummy(slot_idx, *cols):
        # one dummy arc per slot so every group is non-empty; keep slot-sorted order
        s2 = np.concatenate([slot_idx, sl])
        order = np.argsort(s2, kind="stable")
        out = [s2[order]]
        for c, fill in cols:
            out.append(np.concatenate([c, np.full(n, fill, dtype=c.dtype)])[order])
        return out

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # ---- bypass (deletion) sums: row r = arc taken into frame r (r = T: into END)
        cs, cp, cq, cw = with_dummy(ar.cr_slot, (ar.cr_src, DUMMY), (ar.cr_dst, DUMMY),
                                    (ar.cr_w, 0.0))
        if log:
            R = _group_lse(alpha_aug[:, cp] + np.where(cp == DUMMY, NEG_INF, cw) + eb_aug[:, cq], cs, n)
        else:
            R = np.log(_group_sum(alpha_aug[:, cp] * np.exp(cw) * eb_aug[:, cq], cs, n))   # [T+1, n]
        scale = A_aug + B_aug                                                       # [T+1]
        L_del = _lse_cols(R + scale[:, None])

        # ---- wildcard paths
        is_, ip, iw = with_dummy(ar.in_slot, (ar.in_src, DUMMY), (ar.in_w, 0.0))
        if log:
            inj = _group_lse(alpha_aug[:T][:, ip] + iw, is_, n)
        else:
            inj = np.log(_group_sum(alpha_aug[:T][:, ip] * np.exp(iw), is_, n))       # [T, n], scale A_aug[t]
        os_, oq, ow = with_dummy(ar.out_slot, (ar.out_dst, DUMMY), (ar.out_w, 0.0))
        if log:
            out = _group_lse(eb_aug[1:][:, oq] + ow, os_, n)
        else:
            out = np.log(_group_sum(eb_aug[1:][:, oq] * np.exp(ow), os_, n))          # [T, n], scale B_aug[t+1]
        # wildcard chains: one row per (slot, chain length); left-aligned in [n_pairs, Kmax]
        pairs = [(i, K, w) for i in range(n) for K, w in wild_chains(slots[i])]
        if not pairs:                       # every slot pre-wildcarded
            return L_can, L_del.copy(), L_del
        p_slot = np.array([q[0] for q in pairs])
        p_last = np.array([q[1] for q in pairs]) - 1
        p_w = np.array([q[2] for q in pairs])
        P = len(pairs)
        inj_p = inj[:, p_slot] + p_w                                                # [T, P]
        # round 19 extra-sound evidence: an extra "any speech" chain (1 or 2 sounds) between slot
        # i and slot i + 1, fed like slot i + 1's wildcard (inj[:, i + 1]) and drained like slot
        # i's (out[:, i]). Its chain states follow the same recursion as the wildcard chains, and
        # states 0 and 1 of a chain do not depend on the chain's length, so any wildcard row of
        # slot i + 1 with chain weight 0 already holds them (state 1 needs Kmax >= 2). A gap
        # without such a row gets an extra row in the same recursion.
        n_ins = n - 1 if insertion and n > 1 else 0
        Kmax = max(int(p_last.max()) + 1, 2 if n_ins else 1)
        n_extra = 0
        if n_ins:
            zero_row: dict[int, int] = {}
            for r in np.flatnonzero(p_w == 0.0):
                zero_row.setdefault(int(p_slot[r]), int(r))
            ins_row = np.array([zero_row.get(i + 1, -1) for i in range(n - 1)], dtype=np.int64)
            miss = np.flatnonzero(ins_row < 0)
            n_extra = len(miss)
            if n_extra:
                ins_row[miss] = P + np.arange(n_extra)
                inj_p = np.concatenate([inj_p, inj[:, miss + 1]], axis=1)          # [T, P + n_extra]
        logc = np.diff(A_aug)                                                       # log c_t
        lew = tab[:, V + 1] - logc
        leb = tab[:, V] - logc
        R2 = P + n_extra
        # Each state's sum runs over time, x[t] = log(exp(x[t - 1]) + exp(fed[t])) + e[t]. With the sums of e
        # taken off it is a running log-sum, which NumPy does without a step in Python per frame. State k is worked
        # out for the rows whose chain reaches it: `Occ[k][:, at[k][r]]` = log(W_k[t] + b_k[t]) - A[t] of row r.
        lae = np.logaddexp
        cw_, cb_ = np.cumsum(lew)[:, None], np.cumsum(leb)[:, None]
        cw0, cb0 = np.concatenate([[[0.0]], cw_[:-1]]), np.concatenate([[[0.0]], cb_[:-1]])
        need = np.concatenate([p_last, np.ones(n_extra, dtype=np.int64)])
        if n_ins:
            need[ins_row] = np.maximum(need[ins_row], 1)
        Occ, at = [], []
        fed = inj_p
        here = np.arange(R2)
        for k in range(Kmax):
            x = np.empty((T + 1, len(here)))
            x[0] = NEG_INF
            lae.accumulate(fed - cw0, axis=0, out=x[1:])
            x[1:] += cw_                                                            # W_k, a frame down
            b_ = lae.accumulate(x[:-1] - cb0, axis=0)
            b_ += cb_                                                               # b_k
            o = np.empty((T + 1, len(here)))
            o[0] = NEG_INF
            lae(x[1:], b_, out=o[1:])
            col = np.full(R2, -1, dtype=np.int64)
            col[here] = np.arange(len(here))
            Occ.append(o[1:])
            at.append(col)
            if k < Kmax - 1:
                go = need[here] > k
                here, fed = here[go], o[:-1][:, go]
        occ = np.empty((T, P), order="F")
        for k in range(Kmax):
            r = np.flatnonzero(p_last == k)
            occ[:, r] = Occ[k][:, at[k][r]]
        L_pair = _lse_cols(occ + out[:, p_slot] + (A + B_aug[1:])[:, None])
        L_x = np.full(n, NEG_INF)
        np.logaddexp.at(L_x, p_slot, L_pair)
        L_wild = np.logaddexp(L_x, L_del)
        if n_ins:
            L_ins = np.full(n, np.nan)
            ii = np.repeat(np.arange(n - 1), 2)        # (gap i, chain length kk + 1), gap-major
            kk = np.tile([0, 1], n - 1)
            r2 = ins_row[ii]                           # occupancy of state kk of gap i's chain (row ins_row[i])
            occ2 = np.empty((T, len(ii)))                                           # [T, 2(n - 1)]
            for k in (0, 1):
                r = np.flatnonzero(kk == k)
                occ2[:, r] = Occ[k][:, at[k][r2[r]]]
            L2 = _lse_cols(occ2 + out[:, ii] + (A + B_aug[1:])[:, None])
            Lc = np.full(n - 1, NEG_INF)
            np.logaddexp.at(Lc, ii, L2)
            L_ins[:-1] = np.logaddexp(L_can, Lc)
            return L_can, L_wild, L_del, L_ins
    return L_can, L_wild, L_del


def _lse_cols(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=0)
    mm = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return mm + np.log(np.exp(x - mm).sum(axis=0))


# --------------------------------------------------------------------------- Viterbi

def viterbi(lat: Lattice, tab: np.ndarray) -> tuple[float, np.ndarray]:
    """Best state path [T] on the lattice (log domain). Returns (score, path) or (-inf, [])."""
    return viterbis(lat, [tab])[0]


def viterbis(lat: Lattice, tabs: list[np.ndarray]) -> list[tuple[float, np.ndarray]]:
    """viterbi for several emission tables of the same length, frame by frame together."""
    T, B_ = len(tabs[0]), len(tabs)
    S = lat.n_states
    if T == 0:
        return [(NEG_INF, np.zeros(0, dtype=np.int64))] * B_
    E = np.full((T, B_, S + 1), NEG_INF)
    for k, tab in enumerate(tabs):
        E[:, k, :S] = tab[:, _cols(lat.lab, tab.shape[1] - 2)]
    P, W = _padded_preds(lat)
    # predecessors laid out [K+1, S]: the max over them is then an element-wise maximum of
    # contiguous rows (about twice as fast as a reduction over a short last axis); a maximum
    # has no rounding, so the scores are the same numbers. State S is the padding.
    PT = np.concatenate([P.T, np.full((P.shape[1], 1), S)], axis=1)
    WT = np.concatenate([W.T, np.full((P.shape[1], 1), NEG_INF)], axis=1)
    PT = np.concatenate([PT + k * (S + 1) for k in range(B_)], axis=1)
    WT = np.tile(WT, (1, B_))
    E = E.reshape(T, -1)
    D = np.empty((T, B_ * (S + 1)))    # Viterbi scores; back-pointers recomputed on the path only
    D[0] = np.tile(np.append(lat.init, NEG_INF), B_) + E[0]
    for t in range(1, T):
        x = D[t - 1].take(PT)
        x += WT
        np.add(np.maximum.reduce(x, axis=0), E[t], out=D[t])
    D = D.reshape(T, B_, S + 1)
    return [_way_back(D[:, k], P, W, lat.fin) for k in range(B_)]


def _way_back(D, P, W, fin):
    T, S = len(D), D.shape[1] - 1
    x = D[T - 1, :S] + fin
    s = int(x.argmax())
    score = float(x[s])
    if not np.isfinite(score):
        return NEG_INF, np.zeros(0, dtype=np.int64)
    path = np.empty(T, dtype=np.int64)
    path[-1] = s
    # which predecessor each state was reached from is asked T times: plain lists are faster than arrays here
    before = [[(q, v) for q, v in zip(ps, ws) if q < S] for ps, ws in zip(P.tolist(), W.tolist())]
    for t in range(T - 1, 0, -1):
        row = D[t - 1]
        best = NEG_INF
        at = before[s][0][0]
        for q, v in before[s]:
            y = row.item(q) + v
            if y > best:
                best, at = y, q
        path[t - 1] = s = at
    return score, path


# --------------------------------------------------------------------------- public API

def _greedy(lp: np.ndarray):
    from .acoustic import greedy_tokens

    return greedy_tokens(lp)


def score_reference(lp: np.ndarray, ref, *, exact: bool = False,
                    frame_shift: float = 0.02, wild_slots=None, insertion: bool = False) -> Evidence:
    """Per-slot acoustic evidence for `ref` (a pronunciada.types.Reference) given frame
    log-posteriors lp [T, 127].

    wild_slots: indices of slots that are pre-wildcarded in the BASE lattice: they emit the
    "any speech" wildcard and may be skipped (exactly the slot replacement of the L_wild
    construction), so the audio there no longer has to match their reference. Every other
    slot's llr_sub / llr_del / span is computed relative to that base ("explain-away" pass).
    The wildcarded slots themselves report llr_sub = llr_del = 0, alt_index -2."""
    return score_references([lp], ref, exact=exact, frame_shift=frame_shift, wild_slots=wild_slots,
                            insertion=(insertion,))[0]


def score_references(lps, ref, *, exact: bool = False, frame_shift: float = 0.02, wild_slots=None,
                     insertion=(False,)) -> list[Evidence]:
    """score_reference for several outputs of the model for one recording (before and after the language adapter),
    with an `insertion` for each. One pass over the frames serves them all."""
    slots = slots_from_reference(ref)
    fixed = sorted(set(int(i) for i in (wild_slots or ())))
    for i in fixed:
        slots[i] = wild_slot(slots[i])
    lat = build_lattice(slots)
    lps = [np.asarray(lp) for lp in lps]
    together = not exact and len({lp.shape for lp in lps}) == 1 and lps[0].ndim == 2 and len(lps[0]) > 0
    tabs = [emission_table(lp) for lp in lps] if together else [None] * len(lps)
    ready = _tables(slots, lat, tabs) if together else None
    paths = viterbis(lat, tabs) if together and ready else [None] * len(lps)
    return [score_slots(lp, slots, exact=exact, frame_shift=frame_shift, fixed=fixed, insertion=ins,
                        shared=(lat, tabs[k], ready, k, paths[k])) for k, (lp, ins) in enumerate(zip(lps, insertion))]


NEAR = 3                        # sounds on each side that are aligned with a changed part and keep their old evidence


def realign(old: list[Evidence], lps, ref, where, insertion=(False,)) -> list[Evidence]:
    """`old`, the evidence of score_references, after only the rows [a, b) in `where` of the outputs changed. The
    sounds in these rows are aligned again, together with NEAR sounds on each side, in the rows they had."""
    n, T = len(old[0].slots), len(lps[0])
    out = [replace(ev, slots=list(ev.slots), free_tokens=_greedy(np.asarray(lp))) for ev, lp in zip(old, lps)]
    for ev, was in zip(out, old):
        ev.llr_ins = None if getattr(was, "llr_ins", None) is None else np.array(was.llr_ins)
    at = old[0].slots
    for a, b in where:
        hit = [i for i, q in enumerate(at) if q.end_frame > a and q.start_frame < b]
        if not hit:
            continue
        lo, hi = max(0, hit[0] - NEAR), min(n, hit[-1] + 1 + NEAR)
        t0 = 0 if lo == 0 else min(q.start_frame for q in at[lo:hit[0] + 1])
        t1 = T if hi == n else max(q.end_frame for q in at[hit[-1]:hi])
        part = replace(ref, phones=ref.phones[lo:hi])
        for ev, new, ins in zip(out, score_references([lp[t0:t1] for lp in lps], part, insertion=insertion), insertion):
            if not np.isfinite(new.L_can) or new.L_can <= LOG_FLOOR:
                continue
            for i in range(hit[0], hit[-1] + 1):
                q = new.slots[i - lo]
                ev.slots[i] = replace(q, start_frame=q.start_frame + t0, end_frame=q.end_frame + t0)
                if ins and i + 1 < n and ev.llr_ins is not None:
                    ev.llr_ins[i] = new.llr_ins[i - lo]
    return out


def score_slots(lp: np.ndarray, slots: list[Slot], *, exact: bool = False, frame_shift: float = 0.02, fixed=(),
                insertion: bool = False, shared=None) -> Evidence:
    """shared: the lattice, emission table, sums and best path, where score_references has worked them out."""
    T = int(lp.shape[0]) if lp.ndim == 2 else 0
    n = len(slots)
    free = _greedy(lp) if T else []
    lat, tab, ready, k, path = shared or (build_lattice(slots), None, None, 0, None)
    if tab is None:
        tab = emission_table(lp) if T else np.zeros((0, 129))

    res = None
    if T and not exact:
        res = _fast_scores(slots, lat, tab, insertion=insertion, ready=ready, which=k)
    if T and not exact and res is None:      # the scaled pass underflowed outright
        res = _fast_scores(slots, lat, tab, insertion=insertion, log=True)
    if T and (exact or res is None):
        which = [i for i in range(n) if i not in set(fixed)]
        L_can, L_wild, L_del = exact_scores(slots, tab, which=which)
        res = (L_can, L_wild, L_del)
    if T == 0:
        res = (NEG_INF, np.full(n, NEG_INF), np.full(n, NEG_INF))
    L_ins = res[3] if len(res) > 3 else None
    L_can, L_wild, L_del = res[:3]

    if np.isfinite(L_can) and n:
        # stitched values that underflowed (or violate L_wild >= L_can) -> exact recompute
        bad = ~np.isfinite(L_wild) | ~np.isfinite(L_del) | (L_wild < L_can - 1e-6)
        if len(fixed):
            bad[list(fixed)] = False
        if bad.any() and not exact:
            # first the same sums in the log domain, which is one more pass over the lattice;
            # what is still off after that gets a lattice of its own. Every slot takes the log
            # values, not only the flagged ones: where some slots underflowed, others are off by
            # a few nats without tripping the check.
            slow = _fast_scores(slots, lat, tab, insertion=insertion, log=True)
            if slow is not None and np.isfinite(slow[0]):
                L_can = slow[0]       # the scaled pass can lose mass here too (seen: 48 nats)
                keep = np.zeros(n, dtype=bool)
                if len(fixed):
                    keep[list(fixed)] = True
                L_wild = np.where(keep, L_wild, slow[1])
                L_del = np.where(keep, L_del, slow[2])
                if L_ins is not None and len(slow) > 3:
                    L_ins = slow[3]
                bad = ~keep & (~np.isfinite(L_wild) | ~np.isfinite(L_del) | (L_wild < L_can - 1e-6))
        if bad.any() and not exact:
            _, Lw2, Ld2 = exact_scores(slots, tab, which=list(np.flatnonzero(bad)))
            L_wild = np.where(bad, Lw2, L_wild)
            L_del = np.where(bad, Ld2, L_del)

    possible = bool(np.isfinite(L_can))
    if possible:
        llr_sub = np.minimum(L_can - L_wild, 0.0)
        llr_del = np.where(np.isfinite(L_del), L_can - np.maximum(L_del, LOG_FLOOR), -IMPOSSIBLE_LLR)
        llr_del = np.clip(llr_del, IMPOSSIBLE_LLR, -IMPOSSIBLE_LLR)
    else:
        llr_sub = np.full(n, IMPOSSIBLE_LLR)
        llr_del = np.full(n, IMPOSSIBLE_LLR)
    if len(fixed):
        llr_sub = np.array(llr_sub, dtype=np.float64)
        llr_del = np.array(llr_del, dtype=np.float64)
        llr_sub[list(fixed)] = 0.0
        llr_del[list(fixed)] = 0.0

    spans = _spans(lat, slots, tab, T, possible, path)
    free_start = np.array([a for _, a, _ in free], dtype=np.int64)
    free_end = np.array([b for _, _, b in free], dtype=np.int64)
    out = []
    for i, (s, e, k) in enumerate(spans):
        if k >= 0 and e > s:
            ft = lat.first_tok[i][k]
            peak = float(np.exp(lp[s:e, ft].max()))
        else:
            peak = 0.0
        if e > s:
            lo, hi = np.searchsorted(free_end, s, side="right"), np.searchsorted(free_start, e)
            heard = "".join(free[j][0] for j in range(lo, hi))
        else:
            heard = ""
        out.append(SlotEvidence(float(llr_sub[i]), float(llr_del[i]), int(s), int(e), int(k),
                                peak, heard, int(e - s)))
    ev = Evidence(out, float(L_can) if possible else LOG_FLOOR, T, frame_shift, free)
    if insertion:
        ev.llr_ins = (np.minimum(L_can - L_ins, 0.0) if (possible and L_ins is not None)
                      else np.full(n, np.nan))
    return ev


def _spans(lat: Lattice, slots: list[Slot], tab, T: int, possible: bool, best=None):
    n = len(slots)
    if not possible or n == 0:
        return [(0, 0, -1)] * n
    _, path = best or viterbi(lat, tab)
    if len(path) == 0:
        return [(0, 0, -1)] * n
    ps = lat.slot[path]
    tok = lat.is_tok[path]
    out = []
    for i in range(n):
        fr = np.flatnonzero((ps == i) & tok)
        if len(fr):
            out.append((int(fr[0]), int(fr[-1]) + 1, int(lat.alt[path[fr[0]]])))
        else:
            after = np.flatnonzero(ps > i)
            t = int(after[0]) if len(after) else T
            out.append((t, t, -1))
    return out
