import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
from backtest import truth_mask
d = load(); Y = d["Y"]
W = {"m1": .6, "m7": .2, "m7g": .2}
def blend(v, w, days):
    fc = di(WINDOWS[w])
    return sum(W[m] * zero_rule(np.load(ROOT/"preds"/f"{m}_{v}"/f"{w}_raw.npy"), Y, fc, days)[0] for m in W)
for w in ("A", "T1"):
    fc = di(WINDOWS[w]); ok = truth_mask(w) if callable(truth_mask) else None
    T = Y[:, fc+1:fc+17]; ok = ~np.isnan(T)
    old, new = blend("v2", w, 21), blend("v3", w, 365)
    zr = zero_rule(old, Y, fc, 21)[1] & ~zero_rule(old, Y, fc, 365)[1]
    D2 = (new - old) ** 2
    so = np.sqrt(np.mean((old[ok]-T[ok])**2)); sn = np.sqrt(np.mean((new[ok]-T[ok])**2))
    dd = np.sqrt(D2.mean()); dz = np.sqrt(D2[zr].sum()/D2.size)
    print(f"{w}: old {so:.5f} new {sn:.5f} gain {so-sn:.5f}  d {dd:.5f}  d_from_zr {dz:.5f}  "
          f"MSE gain / d^2 = {(so**2-sn**2)/dd**2:.3f}")
# test
fc = di(WINDOWS["test"])
new = sum(W[m]*np.load(ROOT/"preds"/f"{m}{'sel' if m=='m1' else ''}_v3"/"test_zr365.npy") for m in W)
oldraw = sum(W[m]*np.load(ROOT/"preds"/f"{m}{'sel' if m=='m1' else ''}_v3"/"test_raw.npy") for m in W)
zr = zero_rule(new, Y, fc, 21)[1] & ~zero_rule(new, Y, fc, 365)[1]
print("test: series 21-365 dead:", zr.sum(), " RMS contribution of these rows in new file:",
      round(float(np.sqrt((new[zr]**2).sum()/new.size)), 5))
