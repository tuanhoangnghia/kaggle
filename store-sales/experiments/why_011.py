import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
from blend import load_test, read_log1p
from panel import load, di
from m1 import zero_rule
t = load_test(); ids = t.id.values
f = {k: read_log1p(ROOT/"submissions"/v, ids) for k, v in
     {"008": "008_OWN3_holdoutw.csv", "010": "010_OWN5_8seeds.csv", "011": "011_OWN6_v3_zr365.csv"}.items()}
N = len(ids)
s8, s11 = 0.37008, 0.37128
dM = s11**2 - s8**2
R = (f["008"] == 0) & (f["011"] > 0)   # rows revived by 365d rule
print("MSE change 008->011:", round(dM, 6), " revived cells:", R.sum())
ub = (f["011"][R]**2).sum()/N
print("max cost of revival (if truth=0):", round(ub, 6), " => rest costs at least", round(dM-ub, 6))
nr = ~R
for a, b in (("008", "010"), ("010", "011")):
    d2 = ((f[a]-f[b])**2)
    print(f"d({a},{b}) all {np.sqrt(d2.mean()):.5f}  non-revived {np.sqrt(d2[nr].sum()/N):.5f}")
# v3 effect by family: 011 vs 010 on non-revived rows
d2 = ((f["011"]-f["010"])**2) * nr
df = pd.DataFrame({"fam": t.family.values, "d2": d2/N, "diff": (f["011"]-f["010"])*nr})
g = df.groupby("fam").agg(d2=("d2", "sum"), mean_diff=("diff", "mean")).sort_values("d2", ascending=False)
g["share"] = g.d2/g.d2.sum()
print(g.head(10).round(5))
rv = pd.DataFrame({"fam": t.family.values[R], "p": f["011"][R]})
print(rv.groupby("fam").p.agg(["count", "mean"]).sort_values("count", ascending=False).head(8).round(3))
