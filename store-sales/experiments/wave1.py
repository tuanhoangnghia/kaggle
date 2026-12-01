"""Wave 1 submissions (PLAN.md section 4): S1 = B0, S2 = B0_d16, S2a, S2b.
Run: .venv/Scripts/python experiments/wave1.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import (dist_matrix, load_test, log_submission, optimal_weights,  # noqa: E402
                   predict_score, read_log1p, rms, write_sub)

ANCH = ROOT / "data" / "public_subs" / "nina2025_anchors"
test = load_test()
ids = test.id.values

names = ["0.37982", "0.37984", "0.38006", "0.38040"]
P = [read_log1p(ANCH / f"{n}.csv", ids) for n in names]
S = [float(n) for n in names]
D = dist_matrix(P)
print("distance matrix\n", np.round(D, 4))
w, sc = optimal_weights(S, D)
print("QP optimum over 4 anchors:", np.round(w, 3), round(sc, 5))

# S1: B0 = 0.6*[0.37982] + 0.4*[0.38040]
wb = np.array([0.6, 0, 0, 0.4])
b0 = sum(wi * p for wi, p in zip(wb, P))
pred_b0 = predict_score(wb, S, D)
print("B0 predicted:", round(pred_b0, 6))
f = write_sub(b0, "001_B0", ids)
log_submission("S1", f.name, "0.6*0.37982 + 0.4*0.38040 (log1p)", round(pred_b0, 5))


# S2: replace day-16 rows by the same (store,family) day-23 prediction
def day16_fix(base: np.ndarray, families=None) -> np.ndarray:
    out = base.copy()
    key = test.store_nbr.astype(str) + "|" + test.family
    d23 = dict(zip(key[test.date == "2017-08-23"], base[(test.date == "2017-08-23").values]))
    m16 = (test.date == "2017-08-16").values.copy()
    if families is not None:
        m16 &= test.family.isin(families).values
    out[m16] = key[m16].map(d23).values
    return out


s2 = day16_fix(b0)
f = write_sub(s2, "002_B0_d16", ids)
print("S2 d(B0, B0_d16):", round(rms(b0, s2), 5), " changed rows:", int((s2 != b0).sum()))
log_submission("S2", f.name, "B0 with 2017-08-16 rows := own 2017-08-23 prediction", None)

s2a = day16_fix(b0, ["SCHOOL AND OFFICE SUPPLIES"])
write_sub(s2a, "S2a_B0_d16_school", ids)
print("S2a d:", round(rms(b0, s2a), 5), " changed rows:", int((s2a != b0).sum()))

fam7 = ["LAWN AND GARDEN", "LINGERIE", "HOME AND KITCHEN I", "HOME AND KITCHEN II",
        "LIQUOR,WINE,BEER", "DELI", "BEAUTY"]
s2b = day16_fix(b0, fam7)
write_sub(s2b, "S2b_B0_d16_fam7", ids)
print("S2b d:", round(rms(b0, s2b), 5), " changed rows:", int((s2b != b0).sum()))

# what S2 would need to score to be useful: two-way table vs B0
from blend import two_way  # noqa: E402
d = rms(b0, s2)
for m in [0.372, 0.375, 0.378, 0.380, 0.3793, 0.381, 0.383]:
    t, s = two_way(pred_b0, m, d)
    print(f"  if S2 scores {m:.4f}: t*={t:.3f}, best mix {s:.5f}")
