"""Holdout blend check: score of each model, d to the own blend, and simplex-optimal weights on A/T1.

Usage: .venv/bin/python -I experiments/holdout_blend.py m1_v2 m7 m7g m9 [--windows A,T1]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import truth_mask  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
wins = "A,T1"
for a in sys.argv[1:]:
    if a.startswith("--windows="):
        wins = a.split("=")[1]
wins = wins.split(",")
REF = {"m1_v2": 0.6, "m7": 0.2, "m7g": 0.2}   # current own pipeline weights


def vec(name, w):
    return np.load(ROOT / "preds" / name / f"{w}.npy")


def opt_w(X, t):
    k = X.shape[1]
    f = lambda w: np.mean((X @ w - t) ** 2)
    r = minimize(f, np.ones(k) / k, bounds=[(0, 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    return r.x, np.sqrt(r.fun)


allX, allT = [], []
for w in wins:
    T, ok = truth_mask(w)
    t = T[ok]
    X = np.stack([vec(n, w)[ok] for n in args], 1)
    ref = sum(wt * vec(n, w)[ok] for n, wt in REF.items())
    print(f"== {w}: ref blend {np.sqrt(np.mean((ref - t) ** 2)):.5f}")
    for i, n in enumerate(args):
        print(f"   {n:12s} {np.sqrt(np.mean((X[:, i] - t) ** 2)):.5f}  d_to_ref {np.sqrt(np.mean((X[:, i] - ref) ** 2)):.4f}")
    wopt, s = opt_w(X, t)
    print("   opt", dict(zip(args, np.round(wopt, 3))), f"{s:.5f}")
    allX.append(X)
    allT.append(t)
wopt, s = opt_w(np.concatenate(allX), np.concatenate(allT))
print("POOLED opt", dict(zip(args, np.round(wopt, 3))), f"{s:.5f}")
for w, X, t in zip(wins, allX, allT):
    print(f"   pooled weights on {w}: {np.sqrt(np.mean((X @ wopt - t) ** 2)):.5f}")
