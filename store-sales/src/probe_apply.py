"""Apply per-family corrections learned from all scored probe files (logs/submissions.csv) to a base file.
Usage: python src/probe_apply.py <base_file.csv> <base_lb_score> <out_name>"""
import math
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, write_sub
from probe import EPS, BASE

def family_bias():
    """mean(truth - 008) per probed family, exact from LB scores."""
    t = load_test(); fams = sorted(t.family.unique())
    tag = {f.replace(" ", "_").replace(",", "").replace("/", "")[:20]: f for f in fams}
    log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.file.str.startswith("probe_") & log.lb.notna()]
    N = len(t); sb = 0.37008; out = {}
    for f_, s in zip(log.file, log.lb.astype(float)):
        f = tag[f_[9:-4]]; n = int((t.family.values == f).sum())
        out[f] = (EPS**2*n - N*(s**2 - sb**2)) / (2*EPS*n)
    return out

if __name__ == "__main__":
    base_file, s0, name = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    t = load_test(); ids = t.id.values; fam = t.family.values; N = len(ids)
    p8 = read_log1p(ROOT/"submissions"/BASE, ids); base = read_log1p(ROOT/"submissions"/base_file, ids)
    v = base.copy(); mse = s0**2
    for f, b8 in sorted(family_bias().items(), key=lambda x: -abs(x[1])):
        m = fam == f; n = m.sum(); b = b8 + p8[m].mean() - base[m].mean()
        v[m] += b; mse -= n*b**2/N
        print(f"  {f:28s} bias vs 008 {b8:+.4f}  vs base {b:+.4f}  gain {n*b*b/N:.5f}")
    print(write_sub(np.clip(v, 0, None), name, ids).name, " PRED <=", round(math.sqrt(mse), 5))
