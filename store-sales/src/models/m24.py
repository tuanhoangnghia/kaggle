"""M24 - NON-DL model: M12 (LightGBM on the M11 store-level statistical features) with a Tweedie count
likelihood on raw sales; prediction = log1p(mu) - phi*mu^p / (2 (1+mu)^2) (as M23).

Usage: .venv/bin/python -I src/models/m24.py <window> [--power 1.3] [--seeds 0,1] [--n 200000] [--rounds 1500]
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
from m12 import PARAMS, flatten  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


def run(window, power=1.3, n=200000, rounds=1500, seeds=(0,), name="m24", p16="sel", lr=0.05, threads=12):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=True)
    x, c, ids, y, v = hist.training(np.random.default_rng(7), n)
    X = flatten(x, c, ids)
    yy = y.reshape(-1)
    keep = v.reshape(-1) > 0
    X, yy = X[keep], np.expm1(yy[keep].astype(np.float64)).clip(0)
    ncol = X.shape[1]
    cat = [ncol - 5, ncol - 1]
    (xt, ct, it), tt, st = hist.test()
    Xt = flatten(xt, ct, it)
    print(f"[{window}] rows {len(X):,} feats {ncol} build {time.time() - t0:.0f}s", flush=True)
    ds = lgb.Dataset(X, yy, categorical_feature=cat, free_raw_data=False)
    ds.construct()
    prm = dict(PARAMS, objective="tweedie", tweedie_variance_power=power, num_threads=threads, learning_rate=lr)
    mu = np.zeros(len(Xt))
    sub = np.random.default_rng(0).choice(len(X), min(len(X), 1_000_000), replace=False)
    pn = pd_ = 0.0
    for sd in seeds:
        t1 = time.time()
        bst = lgb.train(dict(prm, seed=sd), ds, num_boost_round=rounds)
        mu += bst.predict(Xt) / len(seeds)
        m = bst.predict(X[sub])
        pn += np.sum((yy[sub] - m) ** 2 / np.maximum(m, 1e-3) ** power)
        pd_ += len(sub)
        print(f"  seed {sd} {time.time() - t1:.0f}s", flush=True)
    phi = pn / pd_
    mu = np.clip(mu, 0, None)
    pred = np.clip(np.log1p(mu) - phi * mu ** power / (2 * (1 + mu) ** 2), 0, 18)
    print(f"  phi {phi:.3f}; mean Jensen correction {np.mean(np.log1p(mu) - pred):.4f}", flush=True)
    out = pred.reshape(-1, NF)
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
        print(f"[{window}] {name} RMSLE {float(np.sqrt(np.mean((Mz[ok] - truth[ok]) ** 2))):.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--power", type=float, default=1.3)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--name", default="m24")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    run(a.window, a.power, a.n, a.rounds, tuple(int(s) for s in a.seeds.split(",")), a.name, lr=a.lr, threads=a.threads)
