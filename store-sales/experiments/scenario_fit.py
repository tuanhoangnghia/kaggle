"""What-if for the joint fit (src/probe_groups.py fit): add not-yet-scored files with ASSUMED LB scores
and report the joint-optimum PRED for each scenario. Nothing is written.

Usage: .venv/bin/python -I experiments/scenario_fit.py <lo> <file1.csv>:<s1>,<s2>,... [<file2.csv>:<s1>,...]
  e.g. scenario_fit.py -0.3 cand_m20_bins.csv:0.369,0.371,0.373
With several files, scenarios are taken element-wise (all lists must have the same length).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blend import dist_matrix, load_test, read_log1p  # noqa: E402
from probe import BASE  # noqa: E402
from probe_groups import scored_groups  # noqa: E402


def setup():
    t = load_test(); ids = t.id.values
    log = pd.read_csv(ROOT / "logs" / "submissions.csv")
    log = log[log.lb.notna() & ~log.file.str.startswith("probe_")][["file", "lb"]]
    ext = ROOT / "logs" / "external_scores.csv"
    if ext.exists():
        log = pd.concat([log, pd.read_csv(ext)[["file", "lb"]]])
    names = list(log.file); S = log.lb.values.astype(float)
    P = [read_log1p(ROOT / "submissions" / n, ids) for n in names]
    p8 = read_log1p(ROOT / "submissions" / BASE, ids)
    grp = scored_groups(t); M = np.stack([g[1] for g in grp]).astype(float)
    c = np.array([g[2] for g in grp]) + M @ p8
    return t, ids, names, S, P, M, c


def solve(S, P, M, c, lo):
    N = len(P[0]); K = dist_matrix(P) ** 2
    G = M @ M.T; Gi = np.linalg.pinv(G); A = M @ np.stack(P, 1)
    def gain(w): r = c - A @ w; return r @ Gi @ r / N
    def obj(w): return w @ S ** 2 - 0.5 * w @ K @ w - gain(w)
    k = len(S)
    r = minimize(obj, np.full(k, 1 / k), bounds=[(lo, 1.5 if lo < 0 else 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP",
                 options={"ftol": 1e-15, "maxiter": 2000})
    w = r.x if lo < 0 else np.clip(r.x, 0, None); w /= w.sum()
    return math.sqrt(obj(w)), w


if __name__ == "__main__":
    lo = float(sys.argv[1])
    t, ids, names, S, P, M, c = setup()
    base, _ = solve(S, P, M, c, lo)
    print(f"current joint optimum (lo {lo}): {base:.5f}")
    extra = [(a.split(":")[0], [float(x) for x in a.split(":")[1].split(",")]) for a in sys.argv[2:]]
    Pn = [read_log1p(ROOT / "submissions" / f, ids) for f, _ in extra]
    for f, _ in extra:
        v = Pn[[e[0] for e in extra].index(f)]
        print(f"  {f}: d to best scored file {min(np.sqrt(np.mean((v - p) ** 2)) for p in P):.4f}")
    for j in range(len(extra[0][1])):
        s_new = np.array([sc[j] for _, sc in extra])
        pred, w = solve(np.concatenate([S, s_new]), P + Pn, M, c, lo)
        print(f"  scenario {dict(zip([e[0] for e in extra], s_new))}: PRED {pred:.5f} "
              f"(gain {base - pred:+.5f}); new weights {np.round(w[-len(extra):], 3)}")
