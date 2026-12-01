import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
from backtest import score
d = load(); Y = d["Y"]
W = {"m1": .6, "m7": .2, "m7g": .2}
for v in ("v2", "v3"):
    for w in ("A", "T1"):
        fc = di(WINDOWS[w]); row = []
        for days in (21, 56, 365, 0):
            sc = {}
            for m in W:
                M = np.load(ROOT / "preds" / f"{m}_{v}" / f"{w}_raw.npy")
                if days: M, _ = zero_rule(M, Y, fc, days)
                sc[m] = M
            b = sum(W[m] * sc[m] for m in W)
            row.append(f"{days or 'none'}: m1 {score(sc['m1'], w):.5f} m7 {score(sc['m7'], w):.5f} m7g {score(sc['m7g'], w):.5f} blend {score(b, w):.5f}")
        print(v, w); print("  " + "\n  ".join(row), flush=True)
