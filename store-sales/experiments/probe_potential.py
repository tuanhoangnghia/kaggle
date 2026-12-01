# Oracle upper bound: if we knew the mean residual of each group, how much would RMSLE drop?
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
d = load(); Y = d["Y"]; k = d["keys"]
W = {"m1": .6, "m7": .2, "m7g": .2}
fam = k.family.astype("category").cat.codes.values.astype(int); sto = k.store_nbr.values
for w in ("A", "T1"):
    fc = di(WINDOWS[w])
    B = sum(W[m] * zero_rule(np.load(ROOT/"preds"/f"{m}_v2"/f"{w}_raw.npy"), Y, fc, 21)[0] for m in W)
    T = Y[:, fc+1:fc+17]; ok = ~np.isnan(T); R = np.where(ok, T - B, 0)
    base = np.sqrt((R**2).sum()/ok.sum())
    day = np.tile(np.arange(16), (len(B), 1)); F = np.repeat(fam[:, None], 16, 1); S = np.repeat(sto[:, None], 16, 1)
    groups = {"day (16)": day, "family (33)": F, "store (54)": S, "family x week (66)": F*2 + (day >= 7),
              "family x day (528)": F*16 + day}
    print(f"{w}: base {base:.5f}")
    for name, g in groups.items():
        g = g[ok]; r = R[ok]
        sums = np.bincount(g, r); cnt = np.bincount(g)
        gain = (sums**2 / np.maximum(cnt, 1)).sum() / ok.sum()
        print(f"   oracle per-{name:20s} -> {np.sqrt(base**2 - gain):.5f}  (MSE gain {gain:.5f})")
