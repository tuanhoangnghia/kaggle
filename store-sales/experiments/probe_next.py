# Holdout: after correcting the 14 already-probed families, how much do (a) the 19 other families,
# (b) 16 days (overlapping, joint LS) still add? Ranks days by marginal gain.
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
from probe_apply import family_bias
d = load(); Y = d["Y"]; k = d["keys"]
W = {"m1": .6, "m7": .2, "m7g": .2}
cats = k.family.astype("category"); fam = cats.cat.codes.values.astype(int); names = list(cats.cat.categories)
probed = [names.index(f) for f in family_bias()]
def gain(R, ok, G):  # G: list of masks (cells), joint LS gain
    A = np.stack([g[ok] for g in G], 1).astype(float); r = R[ok]
    a = np.linalg.lstsq(A, r, rcond=None)[0]; return (2*a@(A.T@r) - np.sum((A@a)**2)) / ok.sum()
for w in ("A", "T1"):
    fc = di(WINDOWS[w])
    B = sum(W[m] * zero_rule(np.load(ROOT/"preds"/f"{m}_v2"/f"{w}_raw.npy"), Y, fc, 21)[0] for m in W)
    T = Y[:, fc+1:fc+17]; ok = ~np.isnan(T); R = np.where(ok, T - B, 0)
    F = np.repeat(fam[:, None], 16, 1); day = np.tile(np.arange(16), (len(B), 1))
    base = [F == f for f in probed]
    g0 = gain(R, ok, base)
    rest = gain(R, ok, base + [F == f for f in range(33) if f not in probed]) - g0
    days = gain(R, ok, base + [day == j for j in range(16)]) - g0
    marg = [gain(R, ok, base + [day == j]) - g0 for j in range(16)]
    print(f"{w}: 14 fams {g0:.5f} | +19 other fams {rest:.5f} | +16 days {days:.5f}")
    print("   per-day marginal:", " ".join(f"{j}:{m*1e5:.0f}" for j, m in enumerate(marg)))
