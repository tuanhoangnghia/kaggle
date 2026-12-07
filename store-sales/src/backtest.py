"""Backtest scoring (PLAN.md section 6)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from panel import di, load  # noqa: E402

WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15"}
EXCLUDE = {"B": [18, 25]}


def truth_mask(window):
    d = load()
    fc = di(WINDOWS[window])
    T = d["Y"][:, fc + 1:fc + 17]
    ok = ~np.isnan(T)
    if window in EXCLUDE:
        ok &= ~d["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    return T, ok


def score(M, window) -> float:
    T, ok = truth_mask(window)
    return float(np.sqrt(np.mean((M[ok] - T[ok]) ** 2)))


def score_model(name, windows=("A", "B", "T1", "T2")):
    out = {}
    for w in windows:
        f = ROOT / "preds" / name / f"{w}.npy"
        if f.exists():
            out[w] = score(np.load(f), w)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        r = score_model(name)
        print(name, {k: round(v, 5) for k, v in r.items()},
              "mean", round(float(np.mean(list(r.values()))), 5) if r else None)
