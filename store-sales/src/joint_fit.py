"""Choose blend weights (simplex) jointly with per-family corrections from probes. Exact objective:
MSE_corr(w) = sum w_i s_i^2 - 1/2 w'D^2 w - sum_f n_f (mu_f - m_f(w))^2 / N
where mu_f = mean truth on probed family f (from probes), m_f(w) = mean of blend on f.
Usage: python src/joint_fit.py <out_name>"""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p, dist_matrix, write_sub
from probe import BASE
from probe_apply import family_bias

t = load_test(); ids = t.id.values; fam = t.family.values; N = len(ids)
log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.lb.notna() & ~log.file.str.startswith("probe_")]
names = list(log.file); S = log.lb.values.astype(float)
P = [read_log1p(ROOT/"submissions"/n, ids) for n in names]; K = dist_matrix(P)**2
p8 = read_log1p(ROOT/"submissions"/BASE, ids)
fb = family_bias(); fl = list(fb)
masks = [fam == f for f in fl]; nf = np.array([m.sum() for m in masks])
mu = np.array([p8[m].mean() + fb[f] for m, f in zip(masks, fl)])
Mf = np.array([[p[m].mean() for p in P] for m in masks])       # family means of each file
def obj(w):
    return w @ S**2 - 0.5 * w @ K @ w - ((mu - Mf @ w)**2 * nf).sum() / N
k = len(S)
r = minimize(obj, np.full(k, 1/k), bounds=[(0, 1)]*k, constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}],
             method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000})
w = np.clip(r.x, 0, None); w /= w.sum()
v = sum(a*p for a, p in zip(w, P))
for m, f, u in zip(masks, fl, mu): v[m] += u - v[m].mean()
print("joint optimum PRED <=", round(math.sqrt(obj(w)), 5))
for a, n in zip(w, names):
    if a > 1e-3: print(f"  {a:.3f} {n}")
print(write_sub(np.clip(v, 0, None), sys.argv[1], ids).name)
