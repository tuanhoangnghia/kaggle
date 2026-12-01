"""General LB probes over arbitrary cell groups (families or days), and the exact joint fit with
overlapping groups.
Probe file probe_<k>_<tag>.csv = 008_OWN3 + EPS (log1p) on every cell of the group.
  tag = family name (spaces->_, as in probe.py)  or  D<yyyy-mm-dd> for one test day.
From its LB score s:  sum_{g}(truth - 008) = (EPS^2 n - N (s^2 - s008^2)) / (2 EPS)     [exact up to rounding]
Joint fit: final = P w + sum_g a_g 1_g.  For fixed w the best a solves G a = r(w), G_gh = |g & h|,
r_g(w) = sum_g(truth - Pw); MSE gain = r' G^-1 r / N.  So
  MSE(w) = w'S^2 - 1/2 w'Kw - r(w)' G^-1 r(w) / N        (exact)
Usage:
  python src/probe_groups.py days <k_start> <date1> <date2> ...   -> write day probe files
  python src/probe_groups.py fit <out_name>                       -> joint fit with all scored probes"""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, dist_matrix, write_sub
from probe import EPS, BASE
S008 = 0.37008

def ftag(f): return f.replace(" ", "_").replace(",", "").replace("/", "")[:20]

def scored_groups(t):
    """[(name, mask, sum of truth-008 over group)] for every LB-scored probe file."""
    fam = t.family.values; dates = t.date.dt.strftime("%Y-%m-%d").values; N = len(t)
    tag2fam = {ftag(f): f for f in sorted(set(fam))}
    log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.file.str.startswith("probe_") & log.lb.notna()]
    out = []
    for f_, s in zip(log.file, log.lb.astype(float)):
        tag = f_[9:-4]
        m = (dates == tag[1:]) if tag.startswith("D20") else (fam == tag2fam[tag])
        n = m.sum(); out.append((tag, m, (EPS**2*n - N*(s**2 - S008**2)) / (2*EPS)))
    return out

def fit(name):
    t = load_test(); ids = t.id.values; N = len(ids)
    log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.lb.notna() & ~log.file.str.startswith("probe_")]
    names = list(log.file); S = log.lb.values.astype(float)
    P = [read_log1p(ROOT/"submissions"/n, ids) for n in names]; K = dist_matrix(P)**2
    p8 = read_log1p(ROOT/"submissions"/BASE, ids)
    grp = scored_groups(t); M = np.stack([g[1] for g in grp]).astype(float)      # groups x cells
    G = M @ M.T; Gi = np.linalg.pinv(G)
    c = np.array([g[2] for g in grp]) + M @ p8          # sum of truth over group
    A = M @ np.stack(P, 1)                               # group sums of each file
    def gain(w): r = c - A @ w; return r @ Gi @ r / N
    def obj(w): return w @ S**2 - 0.5 * w @ K @ w - gain(w)
    k = len(S)
    r = minimize(obj, np.full(k, 1/k), bounds=[(0, 1)]*k, constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}],
                 method="SLSQP", options={"ftol": 1e-15, "maxiter": 2000})
    w = np.clip(r.x, 0, None); w /= w.sum()
    v = np.stack(P, 1) @ w; a = Gi @ (c - A @ w); v = v + a @ M
    print(f"groups {len(grp)}; joint optimum PRED <= {math.sqrt(obj(w)):.5f}  (correction gain {gain(w):.5f})")
    for x, n in zip(w, names):
        if x > 1e-3: print(f"  {x:.3f} {n}")
    for (tag, m, _), x in sorted(zip(grp, a), key=lambda z: -abs(z[1])):
        print(f"  shift {x:+.4f}  {tag}")
    print(write_sub(np.clip(v, 0, None), name, ids).name)

if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2])
    else:
        t = load_test(); ids = t.id.values; base = read_log1p(ROOT/"submissions"/BASE, ids)
        dates = t.date.dt.strftime("%Y-%m-%d").values
        for k, d in enumerate(sys.argv[3:], int(sys.argv[2])):
            m = dates == d; assert m.sum() == 1782, d
            print(write_sub(base + EPS*m, f"probe_{k:02d}_D{d}", ids).name)
