"""Calibrate LB score vs 4-window holdout MSE using models with known LB, predict unknown ones.

Usage: .venv/bin/python -I experiments/lb_calib.py <holdout_dir> ...
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import truth_mask  # noqa: E402

WIN = ("A", "B", "T1", "T2")
KNOWN = {"m1_v2": 0.37184, "m7": 0.37653, "m7g": 0.37344, "h_500k_bs": 0.37053,
         "m11_hurdle": 0.37252, "m11_plain": 0.37228}
TM = {w: truth_mask(w) for w in WIN}


def mse(d):
    out = []
    for w in WIN:
        T, ok = TM[w]
        out.append(np.mean((np.load(ROOT / "preds" / d / f"{w}.npy")[ok] - T[ok]) ** 2))
    return np.array(out)


k = {n: mse(n) for n in KNOWN}
x = np.array([v.mean() for v in k.values()])
y = np.array([s * s for s in KNOWN.values()])
a, b = np.polyfit(x, y, 1)
res = y - (a * x + b)
print(f"LB_mse = {a:.3f} * holdout_mse + {b:.5f}; resid rms {np.sqrt(np.mean(res ** 2)):.5f} (MSE)")
for n, xi, yi in zip(KNOWN, x, y):
    print(f"  {n:12s} hold {np.sqrt(xi):.5f} LB {np.sqrt(yi):.5f} fit {np.sqrt(a * xi + b):.5f}")
for n in sys.argv[1:]:
    m = mse(n)
    print(f"  {n:12s} hold {np.sqrt(m.mean()):.5f} -> est LB {np.sqrt(a * m.mean() + b):.5f}")
