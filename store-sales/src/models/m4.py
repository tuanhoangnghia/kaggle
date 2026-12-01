"""M4 direct multi-horizon LightGBM, one model per family (PLAN.md 5.4).

Usage: .venv/Scripts/python src/models/m4.py <window|all>
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from backtest import score  # noqa: E402
from features import FeatureBuilder, make_train  # noqa: E402
from m1 import WINDOWS, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

PRM = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
           feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
           num_threads=18, verbose=-1)
CATS = ["store_nbr", "city", "state", "type", "cluster"]


def run(window, rounds=600, seeds=(0, 1, 2), name="m4"):
    d = load()
    fc = di(WINDOWS[window])
    P = p16fix(d["P"]) if window == "test" else d["P"]
    fb = FeatureBuilder(d, P=P)
    t0 = time.time()
    tr = make_train(fb, fc)
    te = fb.build(fc)
    feats = [c for c in tr.columns if not c.startswith("_") and c != "family"]
    M = np.zeros((d["Y"].shape[0], 16), np.float32)
    for f in np.unique(tr.family):
        a, b = tr[tr.family == f], te[te.family == f]
        if len(b) == 0:
            continue
        ds = lgb.Dataset(a[feats], a._y.values, categorical_feature=CATS)
        p = np.mean([lgb.train(dict(PRM, seed=s), ds, rounds).predict(b[feats]) for s in seeds], 0)
        M[b._s.values, b._t.values - fc - 1] = np.clip(p, 0, None)
    M, _ = zero_rule(M, d["Y"], fc)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}.npy", M)
    msg = f"[{window}] {name} {time.time() - t0:.0f}s"
    if window != "test":
        msg += f" RMSLE {score(M, window):.5f}"
    print(msg, flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    for win in (["A", "T1", "test"] if w == "all" else [w]):
        run(win)
