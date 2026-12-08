"""M23 - NON-DL model: direct multi-horizon LightGBM (M1 features) with a COUNT likelihood (Tweedie / Poisson)
on raw sales instead of L2 on log1p sales.

Prediction = E[log1p Y] approx log1p(mu) - Var/(2 (1+mu)^2), with Tweedie variance Var = phi * mu^p and phi
estimated on the training rows (Pearson). Different inductive bias from every L2-on-log model we have.

Usage: .venv/bin/python -I src/models/m23.py <window> [--obj tweedie|poisson] [--power 1.3] [--seeds 2] [--rounds 800]
Writes preds/<name>/<window>.npy (1782 x 16 log1p; zero rule applied).
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from features import CAT_COLS, FeatureBuilder, make_train  # noqa: E402
from m1 import PARAMS, WINDOWS, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


def run(window, obj="tweedie", power=1.3, seeds=(0, 1), rounds=800, name=None, p16="d23", lr=0.05, threads=12, first_date="2015-01-01"):
    name = name or f"m23_{obj}"
    d = load()
    fc = di(WINDOWS[window])
    P = p16fix(d["P"], p16) if window == "test" and p16 else d["P"]
    fb = FeatureBuilder(d, P=P)
    t0 = time.time()
    tr = make_train(fb, fc, first_date=first_date, step=7)
    te = fb.build(fc)
    feats = [c for c in tr.columns if not c.startswith("_")]
    cats = [c for c in CAT_COLS if c in feats]
    yraw = np.expm1(tr._y.values.astype(np.float64)).clip(0)
    print(f"[{window}] train rows {len(tr):,} feats {len(feats)} build {time.time() - t0:.0f}s", flush=True)
    prm = dict(PARAMS, objective=obj, learning_rate=lr, num_threads=threads)
    if obj == "tweedie":
        prm["tweedie_variance_power"] = power
    ds = lgb.Dataset(tr[feats], yraw, categorical_feature=cats, free_raw_data=False)
    ds.construct()
    mu_te = np.zeros(len(te))
    phi_num = phi_den = 0.0
    sub = np.random.default_rng(0).choice(len(tr), min(len(tr), 2_000_000), replace=False)
    for sd in seeds:
        t1 = time.time()
        bst = lgb.train(dict(prm, seed=sd), ds, num_boost_round=rounds)
        mu_te += bst.predict(te[feats]) / len(seeds)
        mtr = bst.predict(tr[feats].iloc[sub])
        p = power if obj == "tweedie" else 1.0
        phi_num += np.sum((yraw[sub] - mtr) ** 2 / np.maximum(mtr, 1e-3) ** p)
        phi_den += len(sub)
        print(f"  seed {sd} done {time.time() - t1:.0f}s", flush=True)
    del tr, ds
    gc.collect()
    p = power if obj == "tweedie" else 1.0
    phi = phi_num / phi_den
    mu = np.clip(mu_te, 0, None)
    var = phi * mu ** p
    pred = np.clip(np.log1p(mu) - var / (2 * (1 + mu) ** 2), 0, None)
    print(f"  phi {phi:.3f}; mean Jensen correction {np.mean(np.log1p(mu) - pred):.4f}", flush=True)
    M = np.full((d["Y"].shape[0], 16), np.nan, np.float32)
    M[te._s.values, (te._t.values - fc - 1)] = pred
    M = np.nan_to_num(M, nan=0.0)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)
    Mn = np.full_like(M, np.nan)
    Mn[te._s.values, (te._t.values - fc - 1)] = np.log1p(mu)
    np.save(out / f"{window}_logmu.npy", np.nan_to_num(Mn, nan=0.0))
    M, dead = zero_rule(M, d["Y"], fc)
    np.save(out / f"{window}.npy", M)
    if window != "test":
        truth = d["Y"][:, fc + 1:fc + 17]
        ok = ~np.isnan(truth)
        sc = float(np.sqrt(np.mean((M[ok] - truth[ok]) ** 2)))
        L, _ = zero_rule(np.nan_to_num(Mn, nan=0.0), d["Y"], fc)
        sl = float(np.sqrt(np.mean((L[ok] - truth[ok]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f} (log1p(mu) without correction {sl:.5f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--obj", default="tweedie")
    ap.add_argument("--power", type=float, default=1.3)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=800)
    ap.add_argument("--name", default=None)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--first_date", default="2015-01-01")
    a = ap.parse_args()
    run(a.window, a.obj, a.power, tuple(range(a.seeds)), a.rounds, a.name, lr=a.lr, threads=a.threads, first_date=a.first_date)
