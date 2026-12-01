# Simulate: probe family groups in an order chosen from the OTHER window; gain vs number of probes.
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
d = load(); Y = d["Y"]; k = d["keys"]
fam = k.family.astype("category").cat.codes.values.astype(int); names = k.family.astype("category").cat.categories
W = {"m1": .6, "m7": .2, "m7g": .2}
gains = {}
for w in ("A", "T1"):
    fc = di(WINDOWS[w])
    B = sum(W[m] * zero_rule(np.load(ROOT/"preds"/f"{m}_v2"/f"{w}_raw.npy"), Y, fc, 21)[0] for m in W)
    T = Y[:, fc+1:fc+17]; ok = ~np.isnan(T); R = np.where(ok, T - B, 0)
    F = np.repeat(fam[:, None], 16, 1)
    s = np.bincount(F[ok], R[ok], minlength=33); n = np.bincount(F[ok], minlength=33)
    gains[w] = s**2 / n / ok.sum()
    wk = (np.arange(16) >= 7)[None, :].repeat(len(B), 0)
    G = F*2 + wk
    s2 = np.bincount(G[ok], R[ok], minlength=66); n2 = np.bincount(G[ok], minlength=66)
    gains[w+"_fw"] = s2**2/n2/ok.sum()
np.save(ROOT/"logs"/"family_gain.npy", gains["A"] + gains["T1"])
for w, o in (("A", "T1"), ("T1", "A")):
    order = np.argsort(-gains[o]); c = np.cumsum(gains[w][order])
    print(f"{w} (order from {o}): probes 5/10/15/20/33 -> MSE gain " + " / ".join(f"{c[i-1]:.5f}" for i in (5, 10, 15, 20, 33)))
    print("   top families in", w, ":", ", ".join(f"{names[i]} {gains[w][i]:.5f}" for i in np.argsort(-gains[w])[:6]))
