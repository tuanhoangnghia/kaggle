"""M1 direct multi-horizon LightGBM (PLAN.md 5.1).

Usage: .venv/Scripts/python src/models/m1.py <window> [seeds] [rounds]
  window in A, B, T1, T2, test
Writes preds/m1/<window>.npy  (1782 x 16 log1p predictions, zero rule applied)
"""
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import CAT_COLS, FeatureBuilder, make_train  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15",
           "test": "2017-08-15"}
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=255, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              max_bin=255, num_threads=18, verbose=-1)


def zero_rule(pred, Y, c, days=21):
    dead = np.nansum(np.nan_to_num(Y[:, c - days + 1:c + 1]), axis=1) == 0
    pred = pred.copy()
    pred[dead] = 0
    return pred, dead


def run(window, seeds=(0, 1, 2), rounds=800, name="m1", first_date="2015-01-01", params=None,
        p16="d23", drop_cols=(), extra=False, step=7, tau=None):
    d = load()
    fc = di(WINDOWS[window])
    P = p16fix(d["P"], p16) if window == "test" and p16 else d["P"]
    fb = FeatureBuilder(d, P=P, extra=extra)
    t0 = time.time()
    tr = make_train(fb, fc, first_date=first_date, step=step)
    te = fb.build(fc)
    feats = [c for c in tr.columns if not c.startswith("_") and c not in drop_cols]
    cats = [c for c in CAT_COLS if c in feats]
    print(f"[{window}] train rows {len(tr):,}  feats {len(feats)}  build {time.time() - t0:.0f}s", flush=True)
    wt = None if tau is None else np.exp((tr._t.values - fc) / tau).astype(np.float32)
    ds = lgb.Dataset(tr[feats], tr._y.values, weight=wt, categorical_feature=cats, free_raw_data=True)
    ds.construct()
    del tr
    gc.collect()
    pred = np.zeros(len(te))
    prm = dict(PARAMS, **(params or {}))
    for sd in seeds:
        t1 = time.time()
        bst = lgb.train(dict(prm, seed=sd), ds, num_boost_round=rounds)
        pred += bst.predict(te[feats]) / len(seeds)
        print(f"  seed {sd} done {time.time() - t1:.0f}s", flush=True)
    M = np.full((d["Y"].shape[0], 16), np.nan, np.float32)
    M[te._s.values, (te._t.values - fc - 1)] = np.clip(pred, 0, None)
    M = np.nan_to_num(M, nan=0.0)  # never-sold series -> 0
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)  # before zero rule
    M, dead = zero_rule(M, d["Y"], fc)
    np.save(out / f"{window}.npy", M)
    if window != "test":
        truth = d["Y"][:, fc + 1:fc + 17]
        ok = ~np.isnan(truth)
        sc = float(np.sqrt(np.mean((M[ok] - truth[ok]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f}  (zero-rule series {dead.sum()})", flush=True)
        imp = bst.feature_importance("gain")
        top = np.argsort(-imp)[:15]
        print("  top gain:", ", ".join(f"{feats[i]}" for i in top))
        return sc
    return None


if __name__ == "__main__":
    w = sys.argv[1]
    ns = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    run(w, seeds=tuple(range(ns)), rounds=rounds)
