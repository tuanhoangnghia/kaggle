"""Sensitivity of the joint fit to (a) weight bounds, (b) dropping pub2 subsets, (c) score errors."""
import sys, math, importlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import probe_groups as pg
from blend import read_log1p
from scipy.optimize import minimize
t = pg.load_test(); ids = t.id.values; N = len(ids)
log = pd.read_csv(ROOT/"logs/submissions.csv"); log = log[log.lb.notna() & ~log.file.str.startswith("probe_")][["file","lb"]]
ext = pd.read_csv(ROOT/"logs/external_scores.csv")[["file","lb"]]
pub = pd.read_csv(ROOT/"logs/external_scores_pub2.csv")[["file","lb"]]
p8 = read_log1p(ROOT/"submissions"/pg.BASE, ids)
grp = pg.scored_groups(t); M = np.stack([g[1] for g in grp]).astype(float); Gi = np.linalg.pinv(M @ M.T)
cg = np.array([g[2] for g in grp]) + M @ p8
cache = {}
def L(n):
    if n not in cache: cache[n] = read_log1p(ROOT/"submissions"/n, ids)
    return cache[n]
def run(tab, lo, hi, noise=None):
    names = list(tab.file); S = tab.lb.values.astype(float)
    P = np.stack([L(n) for n in names], 1); sq = (P**2).sum(0); K = (sq[:,None]+sq[None,:]-2*P.T@P)/N
    A = M @ P
    def obj(w, S=S): r = cg - A @ w; return w @ S**2 - 0.5*w @ K @ w - r @ Gi @ r / N
    k = len(S); AtGi = A.T @ Gi
    def jac(w): return S**2 - K @ w + 2 * AtGi @ (cg - A @ w) / N      # exact gradient (quadratic objective)
    r = minimize(obj, np.full(k, 1/k), jac=jac, bounds=[(lo, hi)]*k,
                 constraints=[{"type":"eq","fun":lambda w: w.sum()-1, "jac": lambda w: np.ones_like(w)}],
                 method="SLSQP", options={"ftol":1e-15, "maxiter":3000})
    w = r.x; out = math.sqrt(obj(w))
    if noise:   # true score error of +-noise on pub2 files only (uniform), fixed w
        rng = np.random.default_rng(1); ispub = np.array([n.startswith("pub2/") for n in names])
        mc = [math.sqrt(max(obj(w, S + ispub*rng.uniform(-noise, noise, k)), 0)) for _ in range(2000)]
        return out, np.abs(w).sum(), np.percentile(mc, [50, 99])
    return out, np.abs(w).sum()
base = pd.concat([log, ext])
if __name__ == "__main__":
    print("no pub2            (-0.3,1.5):", run(base, -0.3, 1.5))
    allt = pd.concat([base, pub])
    for lo, hi in [(-0.3, 1.5), (-0.15, 1.2), (-0.05, 1.0), (0, 1)]:
        print(f"all pub2 ({lo},{hi}):", run(allt, lo, hi))
    print("noise 2e-5 on pub2 :", run(allt, -0.3, 1.5, noise=2e-5))
    print("noise 5e-5 on pub2 :", run(allt, -0.3, 1.5, noise=5e-5))
    for tag, mask in [("drop nina anchors", ~pub.file.str.contains("anchors")),
                      ("drop markbquant all", ~pub.file.str.contains("markbquant|mbq_ds")),
                      ("drop mbq_ds inputs", ~pub.file.str.contains("mbq_ds")),
                      ("only nina anchors", pub.file.str.contains("anchors"))]:
        print(f"{tag:20s}:", run(pd.concat([base, pub[mask]]), -0.3, 1.5))
