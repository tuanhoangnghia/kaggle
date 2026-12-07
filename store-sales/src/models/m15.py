"""M15 - non-DL model: per-family ridge regression on the M11 store-level statistical features.

Rows = (store, origin, target, family) sampled like M11. For each of the 33 families a ridge model
predicts log1p sales minus the 28-day level from standardised statistics + calendar/holiday context
+ one-hot store and horizon. Linear => structurally very different from trees and neural nets.

Usage: .venv/bin/python -I src/models/m15.py <window> [--n 200000] [--alpha 10]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from m11 import EXCLUDE, NF, NS, WINDOWS, H, History, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


def design(x, ctx, ids, h):
    """Per-family design matrices: (n, F) for each family j -> list of arrays."""
    n = x.shape[0]
    st = np.eye(NS, dtype=np.float32)[ids[:, 0]]
    hh = np.eye(H, dtype=np.float32)[np.clip(h, 0, H - 1)]
    base = np.concatenate([ctx, st, hh], 1)
    return [np.concatenate([x[:, j, :], x[:, j, :1] ** 2, base], 1) for j in range(NF)]


def fit_ridge(X, y, w, alpha):
    mu = (X * w[:, None]).sum(0) / w.sum()
    sd = np.sqrt(((X - mu) ** 2 * w[:, None]).sum(0) / w.sum()) + 1e-3
    Z = (X - mu) / sd
    ym = (y * w).sum() / w.sum()
    A = (Z * w[:, None]).T @ Z + alpha * np.eye(Z.shape[1])
    b = (Z * w[:, None]).T @ (y - ym)
    beta = np.linalg.solve(A, b)
    return mu, sd, beta, ym


def run(window, n=200000, alpha=10.0, name="m15", p16="sel", seed=3):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=True)
    rng = np.random.default_rng(seed)
    lo = 800
    t = rng.integers(lo, hist.cut, n)
    r = rng.random(n) < 0.48
    t[r] = rng.integers(max(lo, hist.cut - 290), hist.cut, r.sum())
    o = t - rng.integers(H, size=n)
    s = rng.integers(NS, size=n)
    keep = hist.opened[t, s]
    o, t, s = o[keep], t[keep], s[keep]
    x, c, ids = hist.build(o, t, s)
    y = hist.log[t, s]
    v = hist.valid[t, s].astype(np.float64)
    Xs = design(x, c, ids, t - o)
    (xt, ct, it), tt, st = hist.test()
    Xt = design(xt, ct, it, tt - (fc + 1))
    out = np.zeros((len(tt), NF), np.float32)
    for j in range(NF):
        lvl = x[:, j, 0]
        mu, sd, beta, ym = fit_ridge(Xs[j].astype(np.float64), (y[:, j] - lvl).astype(np.float64), v[:, j] + 1e-9, alpha)
        out[:, j] = xt[:, j, 0] + ym + ((Xt[j] - mu) / sd) @ beta
    print(f"[{window}] fitted {NF} ridge models on {len(o):,} store-samples in {time.time() - t0:.0f}s", flush=True)
    out = np.clip(out, 0, 18)
    M = np.zeros((NS * NF, H), np.float32)
    hh = tt - (fc + 1)
    for j in range(NF):
        M[st * NF + j, hh] = out[:, j]
    first = (np.nan_to_num(dd["Y"][:, :fc + 1]) > 0).any(1)
    M[~first] = 0
    od = ROOT / "preds" / name
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(od / f"{window}.npy", Mz)
    if window != "test":
        truth = dd["Y"][:, fc + 1:fc + 17]
        ok = ~np.isnan(truth)
        if window in EXCLUDE:
            ok &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
        print(f"[{window}] {name} RMSLE {np.sqrt(np.mean((Mz[ok] - truth[ok]) ** 2)):.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--name", default="m15")
    a = ap.parse_args()
    run(a.window, a.n, a.alpha, a.name)
