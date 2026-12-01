import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
d = load(); Y = d["Y"]; fam = d["keys"].family.astype("category").cat.codes.values.astype(int)
g = np.load(ROOT/"logs"/"family_gain.npy"); order = np.argsort(-g); EPS = 0.3
for w in ("A", "T1"):
    fc = di(WINDOWS[w]); T = Y[:, fc+1:fc+17]; ok = ~np.isnan(T)
    comp = [zero_rule(np.load(ROOT/"preds"/f"{m}_v2"/f"{w}_raw.npy"), Y, fc, 21)[0][ok] for m in ("m1", "m7", "m7g")]
    base = .6*comp[0] + .2*comp[1] + .2*comp[2]; y = T[ok]; F = np.repeat(fam[:, None], 16, 1)[ok]; N = len(y)
    lb = lambda p: round(float(np.sqrt(np.mean((np.clip(p, 0, None) - y)**2))), 5)
    sb = lb(base); out = []
    for n in (5, 10, 15, 20, 33):
        v = base.copy(); pred_mse = sb**2
        for f in order[:n]:
            m = F == f; nf = m.sum(); sp = lb(base + EPS*m)
            bias = (EPS**2*nf - N*(sp**2 - sb**2)) / (2*EPS*nf)   # mean(y - base) on family f
            v[m] += bias; pred_mse -= nf*bias**2/N
        out.append(f"{n}: pred {np.sqrt(pred_mse):.5f} true {lb(v):.5f}")
    print(f"{w} base {sb:.5f} | " + " | ".join(out))
