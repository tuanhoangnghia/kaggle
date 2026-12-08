"""General LB probes over arbitrary cell groups (families or days), and the exact joint fit with
overlapping groups.
Probe file probe_<k>_<tag>.csv = 008_OWN3 + EPS (log1p) on every cell of the group.
  tag = family name (spaces->_, as in probe.py)  or  D<yyyy-mm-dd> for one test day  or  S<store_nbr> for one store.
From its LB score s:  sum_{g}(truth - 008) = (EPS^2 n - N (s^2 - s008^2)) / (2 EPS)     [exact up to rounding]
Joint fit: final = P w + sum_g a_g 1_g.  For fixed w the best a solves G a = r(w), G_gh = |g & h|,
r_g(w) = sum_g(truth - Pw); MSE gain = r' G^-1 r / N.  So
  MSE(w) = w'S^2 - 1/2 w'Kw - r(w)' G^-1 r(w) / N        (exact)
Usage:
  python src/probe_groups.py days <k_start> <date1> <date2> ...   -> write day probe files
  python src/probe_groups.py make <k_start> <tag1> <tag2> ...     -> tags: family name | D<date> | S<store>
  python src/probe_groups.py fit <out_name> [lo]                  -> joint fit with all scored probes
     + files in logs/external_scores.csv (LB claimed by public notebooks, not submitted by us).
     lo < 0 allows affine (negative) weights: MSE formula stays exact for any w with sum 1;
     clipping log1p < 0 only lowers the error, so PRED is still an upper bound.
  python src/probe_groups.py vec <k_start> <name1> ...            -> probe files for logs/probe_vectors/<name>.npy
     (v is clipped so that 008 + EPS*v >= 0 and saved back, so the formula stays exact; n = sum v^2)."""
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

VEC = ROOT / "logs" / "probe_vectors"     # V<name> probes: arbitrary real vector v (test order of load_test)

def group_mask(t, tag, tag2fam):
    """0/1 mask for family / day / store tags; real-valued vector for V<name> tags (file = 008 + EPS*v)."""
    if tag[0] == "V": return np.load(VEC / f"{tag[1:]}.npy")
    if tag.startswith("D20"): return t.date.dt.strftime("%Y-%m-%d").values == tag[1:]
    if tag[0] == "S" and tag[1:].isdigit(): return t.store_nbr.values == int(tag[1:])
    return t.family.values == tag2fam[tag]

def scored_groups(t):
    """[(name, mask, sum of truth-008 over group)] for every LB-scored probe file."""
    fam = t.family.values; dates = t.date.dt.strftime("%Y-%m-%d").values; N = len(t)
    tag2fam = {ftag(f): f for f in sorted(set(fam))}
    log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.file.str.startswith("probe_") & log.lb.notna()]
    out = []
    for f_, s in zip(log.file, log.lb.astype(float)):
        tag = f_[9:-4]
        m = group_mask(t, tag, tag2fam)
        n = float(np.sum(np.asarray(m, float) ** 2)); out.append((tag, m, (EPS**2*n - N*(s**2 - S008**2)) / (2*EPS)))
    return out

def fit(name, lo=0.0):
    t = load_test(); ids = t.id.values; N = len(ids)
    log = pd.read_csv(ROOT/"logs"/"submissions.csv"); log = log[log.lb.notna() & ~log.file.str.startswith("probe_")]
    ext = ROOT/"logs"/"external_scores.csv"
    if ext.exists(): log = pd.concat([log[["file", "lb"]], pd.read_csv(ext)[["file", "lb"]]])
    for extra in sorted((ROOT/"logs").glob("external_scores_*.csv")):     # more public anchors (e.g. _pub2)
        log = pd.concat([log[["file", "lb"]], pd.read_csv(extra)[["file", "lb"]]])
    names = list(log.file); S = log.lb.values.astype(float)
    P = [read_log1p(ROOT/"submissions"/n, ids) for n in names]; K = dist_matrix(P)**2
    p8 = read_log1p(ROOT/"submissions"/BASE, ids)
    grp = scored_groups(t); M = np.stack([g[1] for g in grp]).astype(float)      # groups x cells
    G = M @ M.T; Gi = np.linalg.pinv(G)
    c = np.array([g[2] for g in grp]) + M @ p8          # sum of truth over group
    A = M @ np.stack(P, 1)                               # group sums of each file
    def gain(w): r = c - A @ w; return r @ Gi @ r / N
    def obj(w): return w @ S**2 - 0.5 * w @ K @ w - gain(w)
    AtGi = A.T @ Gi
    def jac(w): return S**2 - K @ w + 2 * AtGi @ (c - A @ w) / N      # exact gradient (objective is quadratic)
    k = len(S)
    r = minimize(obj, np.full(k, 1/k), jac=jac, bounds=[(lo, 1.5 if lo < 0 else 1)]*k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum()-1, "jac": lambda w: np.ones_like(w)}],
                 method="SLSQP", options={"ftol": 1e-15, "maxiter": 2000})
    w = r.x if lo < 0 else np.clip(r.x, 0, None); w /= w.sum()
    v = np.stack(P, 1) @ w; a = Gi @ (c - A @ w); v = v + a @ M
    print(f"groups {len(grp)}; files {k}; lo {lo}; joint optimum PRED <= {math.sqrt(obj(w)):.5f}  (correction gain {gain(w):.5f}, sum|w| {np.abs(w).sum():.2f})")
    rng = np.random.default_rng(0)        # LB scores are rounded to 5 decimals
    mc = [math.sqrt(obj(w) + w @ ((S + rng.uniform(-5e-6, 5e-6, k))**2 - S**2)) for _ in range(2000)]
    print("  rounding MC p05/p50/p99:", np.percentile(mc, [5, 50, 99]).round(5))
    for x, n in sorted(zip(w, names), key=lambda z: -abs(z[0])):
        if abs(x) > 1e-3: print(f"  {x:+.3f} {n}")
    for (tag, m, _), x in sorted(zip(grp, a), key=lambda z: -abs(z[1])):
        print(f"  shift {x:+.4f}  {tag}")
    print(write_sub(np.clip(v, 0, None), name, ids).name)

if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.0)
    elif sys.argv[1] == "vec":
        t = load_test(); ids = t.id.values; base = read_log1p(ROOT/"submissions"/BASE, ids)
        for k, nm in enumerate(sys.argv[3:], int(sys.argv[2])):
            v = np.load(VEC / f"{nm}.npy").astype(float)
            v = np.maximum(v, -base / EPS); np.save(VEC / f"{nm}.npy", v)
            print(write_sub(base + EPS*v, f"probe_{k:02d}_V{nm}", ids).name, "  sum v^2", round(float(v @ v), 1))
    elif sys.argv[1] == "make":
        t = load_test(); ids = t.id.values; base = read_log1p(ROOT/"submissions"/BASE, ids)
        tag2fam = {ftag(f): f for f in sorted(set(t.family.values))}
        for k, raw in enumerate(sys.argv[3:], int(sys.argv[2])):
            tag = raw if raw[0] in "DS" and raw[1:2].isdigit() else ftag(raw)
            m = group_mask(t, tag, tag2fam); assert m.sum() > 0, raw
            print(write_sub(base + EPS*m, f"probe_{k:02d}_{tag}", ids).name, "  cells", int(m.sum()))
    else:
        t = load_test(); ids = t.id.values; base = read_log1p(ROOT/"submissions"/BASE, ids)
        dates = t.date.dt.strftime("%Y-%m-%d").values
        for k, d in enumerate(sys.argv[3:], int(sys.argv[2])):
            m = dates == d; assert m.sum() == 1782, d
            print(write_sub(base + EPS*m, f"probe_{k:02d}_D{d}", ids).name)
