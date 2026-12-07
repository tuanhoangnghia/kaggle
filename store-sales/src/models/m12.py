"""M12 - non-DL model: LightGBM on the M11 store-level statistical features.

Rows = (store, origin, target, family) sampled exactly like M11 (random origin, horizon 1..16),
features = M11 per-family statistics + calendar/holiday context + store/family ids.

Usage: .venv/bin/python -I src/models/m12.py <window> [--n 200000] [--rounds 1500] [--seeds 0,1,2]
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from m11 import EXCLUDE, NF, NS, WINDOWS, H, History, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=255, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              max_bin=255, num_threads=20, verbose=-1)


def flatten(x, ctx, ids):
    n = x.shape[0]
    fam = np.tile(np.arange(NF), n)
    X = np.concatenate([x.reshape(n * NF, -1), np.repeat(ctx, NF, 0),
                        np.repeat(ids, NF, 0).astype(np.float32), fam[:, None].astype(np.float32)], 1)
    return X


def run(window, n=200000, rounds=1500, seeds=(0,), name="m12", p16="sel", lr=0.05):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=True)
    rng = np.random.default_rng(7)
    x, c, ids, y, v = hist.training(rng, n)
    X = flatten(x, c, ids)
    yy = y.reshape(-1)
    keep = v.reshape(-1) > 0
    X, yy = X[keep], yy[keep]
    nf = x.shape[-1]
    ncol = X.shape[1]
    cat = [ncol - 5, ncol - 1]                      # store id, family id
    (xt, ct, it), tt, st = hist.test()
    Xt = flatten(xt, ct, it)
    print(f"[{window}] rows {len(X):,} feats {ncol} (stat {nf}) build {time.time() - t0:.0f}s", flush=True)
    ds = lgb.Dataset(X, yy, categorical_feature=cat, free_raw_data=True)
    ds.construct()
    pred = np.zeros(len(Xt))
    for sd in seeds:
        t1 = time.time()
        bst = lgb.train(dict(PARAMS, seed=sd, learning_rate=lr), ds, num_boost_round=rounds)
        pred += bst.predict(Xt) / len(seeds)
        print(f"  seed {sd} {time.time() - t1:.0f}s", flush=True)
    out = np.clip(pred, 0, None).reshape(-1, NF)
    M = np.zeros((NS * NF, H), np.float32)
    hh = tt - (fc + 1)
    for j in range(NF):
        M[st * NF + j, hh] = out[:, j]
    first = (np.nan_to_num(dd["Y"][:, :fc + 1]) > 0).any(1)
    M[~first] = 0
    o = ROOT / "preds" / name
    o.mkdir(parents=True, exist_ok=True)
    np.save(o / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(o / f"{window}.npy", Mz)
    if window != "test":
        truth = dd["Y"][:, fc + 1:fc + 17]
        ok = ~np.isnan(truth)
        if window in EXCLUDE:
            ok &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
        sc = float(np.sqrt(np.mean((Mz[ok] - truth[ok]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--name", default="m12")
    a = ap.parse_args()
    run(a.window, a.n, a.rounds, tuple(int(s) for s in a.seeds.split(",")), a.name, lr=a.lr)
