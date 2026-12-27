"""The "is this sound graded below 2" head (lt2) inside sound_B.npz, for the English sound grade with the add-on.

The experts of speechocean762 give four sounds in five the full 2, so the order of the sounds turns on whether one is
below 2. The head is fitted on every rated speaker of the training half and calibrated on speaker folds. Its weight in the
grade (judge.FULL_WEIGHT) was chosen with 26 speakers kept out of the fit: those with crc32(speaker) % 5 == 0.

    python -m bench.calib.train_sound_below2 FEATURES.pkl [FEATURES.pkl ...]

Each file holds a pickled tuple whose first item is the list of feature rows (features.phone_rows with utt, speaker and the label columns) of the training half.
The head is added to pronunciada/data/calib/sound_B.npz; the heads already there are not touched.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bench.calib.common import export_trees, fit, fit_calib, raw, speaker_folds, table_columns, walker_parity
from bench.calib.train_sound import labels_so762
from pronunciada import features as F
from pronunciada.calibrate import LevelModel

PARAMS = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=80)


def main(files: list[str]) -> None:
    path = Path(F.__file__).parent / "data" / "calib" / "sound_B.npz"
    before = LevelModel(path)
    df = pd.DataFrame([r for f in files for r in pickle.loads(Path(f).read_bytes())[0]])
    df = df.sort_values(["utt", "ref_kind", "phone_index"], kind="stable").reset_index(drop=True)
    t = table_columns(df)
    y, spk = labels_so762(t)["reg"], df.speaker.astype(str).values
    X, cat = before.matrix(t), F.categorical_mask(before.num, before.cat, before.vocab)
    ok = np.flatnonzero(np.isfinite(y))
    below = (y < 2).astype(float)
    z = np.full(len(y), np.nan)
    for a, b in speaker_folds(spk[ok]):
        z[ok[b]] = raw(fit("prob", PARAMS, X[ok[a]], below[ok[a]], cat), X[ok[b]])
    model = fit("prob", PARAMS, X[ok], below[ok], cat)
    platt = fit_calib(z[ok], below[ok].astype(int), "platt")
    trees = export_trees(model, X.shape[1])
    with np.load(path, allow_pickle=False) as q:
        arrays = {k: q[k] for k in q.files}
    meta = json.loads(bytes(arrays["meta"]).decode())
    arrays.update({f"lt2/{k}": np.asarray(v) for k, v in trees.items()})
    meta["heads"]["lt2"] = {"kind": "prob", "n_trees": int(len(trees["roots"])), "depth": int(trees["depth"]),
                            "calib": {"kind": "platt", "params": [float(v) for v in platt["params"]]}}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrays)
    after, old = LevelModel(path).predict(X=X), before.predict(X=X)
    assert all(np.array_equal(after[h], old[h], equal_nan=True) for h in old if h != "lt2")
    print(f"rank order on speakers not in the fit {spearmanr(-z[ok], y[ok])[0]:.4f}; walker {walker_parity(model, X[ok[:20000]])}")


if __name__ == "__main__":
    main(sys.argv[1:])
