"""Leave-one-window-out evaluation of blends over the 4 backtest windows (A, B, T1, T2).

For each held-out window: fit simplex weights on the other windows (global, and optionally
per-family shrunk towards global), score on the held-out one. Reports the mean over windows.

Usage: .venv/bin/python -I experiments/multiwindow.py m1_v2 m7 m7g h_500k_bs ... [--fam]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import truth_mask  # noqa: E402
from panel import load  # noqa: E402

WIN = ["A", "B", "T1", "T2"]


def simplex(X, t, w0=None):
    k = X.shape[1]
    r = minimize(lambda w: np.mean((X @ w - t) ** 2), np.ones(k) / k if w0 is None else w0,
                 bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    return r.x


def main(models, fam_mode=False):
    fam = load()["keys"].family.values
    data = {}
    for w in WIN:
        if not all((ROOT / "preds" / m / f"{w}.npy").exists() for m in models):
            continue
        T, ok = truth_mask(w)
        X = np.stack([np.load(ROOT / "preds" / m / f"{w}.npy") for m in models], -1)
        data[w] = (X, T, ok)
    wins = list(data)
    print("windows:", wins)
    for m_i, m in enumerate(models):
        print(f"  {m:14s}", " ".join(f"{w}:{np.sqrt(np.mean((data[w][0][..., m_i][data[w][2]] - data[w][1][data[w][2]]) ** 2)):.5f}" for w in wins))
    res = {"global": [], "fam25": [], "fam50": []}
    for ho in wins:
        tr = [w for w in wins if w != ho]
        Xtr = np.concatenate([data[w][0][data[w][2]] for w in tr])
        ttr = np.concatenate([data[w][1][data[w][2]] for w in tr])
        wg = simplex(Xtr, ttr)
        X, T, ok = data[ho]
        pg = X @ wg
        res["global"].append(np.mean((pg[ok] - T[ok]) ** 2))
        if fam_mode:
            pf = pg.copy()
            for f in np.unique(fam):
                r = fam == f
                Xf = np.concatenate([data[w][0][r][data[w][2][r]] for w in tr])
                tf = np.concatenate([data[w][1][r][data[w][2][r]] for w in tr])
                pf[r] = X[r] @ simplex(Xf, tf, wg)
            for a, k in ((0.25, "fam25"), (0.5, "fam50")):
                p = (1 - a) * pg + a * pf
                res[k].append(np.mean((p[ok] - T[ok]) ** 2))
        print(f"  holdout {ho}: global weights {dict(zip(models, np.round(wg, 3)))} -> {np.sqrt(res['global'][-1]):.5f}")
    for k, v in res.items():
        if v:
            print(f"LOWO {k:7s}: mean MSE {np.mean(v):.6f}  (rmse {np.sqrt(np.mean(v)):.5f})  per-window {np.round(np.sqrt(v), 5)}")
    wall = simplex(np.concatenate([data[w][0][data[w][2]] for w in wins]), np.concatenate([data[w][1][data[w][2]] for w in wins]))
    print("weights fitted on all windows:", dict(zip(models, np.round(wall, 3))))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args, "--fam" in sys.argv)
