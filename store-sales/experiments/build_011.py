import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from panel import load, di
from m1 import WINDOWS, zero_rule
from blend import load_test, read_log1p, write_sub, rms
import candidate
d = load(); Y = d["Y"]; fc = di(WINDOWS["test"])
W = {"m1sel_v3": .6, "m7_v3": .2, "m7g_v3": .2}
ids = load_test().id.values
comp = {}
for m in W:
    M = np.load(ROOT / "preds" / m / "test_raw.npy")
    M, dead = zero_rule(M, Y, fc, days=365)
    np.save(ROOT / "preds" / m / "test_zr365.npy", M)
    comp[m] = M
print("dead series (365d):", int(dead.sum()), " (21d):", int(zero_rule(M, Y, fc, 21)[1].sum()))
B = sum(W[m] * comp[m] for m in W)
# map to test id order using candidate.test_vector machinery
for m in W:
    np.save(ROOT / "preds" / m / "test.npy", comp[m])
v = sum(W[m] * candidate.test_vector(m) for m in W)
out = write_sub(v, "011_OWN6_v3_zr365", ids)
old = read_log1p(ROOT / "submissions" / "008_OWN3_holdoutw.csv", ids)
print("wrote", out)
print("d(011, 008_OWN3) =", round(rms(v, old), 5))
diff = (v - old) ** 2
