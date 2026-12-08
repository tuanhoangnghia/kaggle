"""Estimate LB and joint-fit gain for NOT-yet-scored candidate files (ước đoán, calibrated on scored own models).

LB^2 = S032^2 + d^2 - 2c with d = RMS distance (log1p) to 032 and c = information term. For scored own single models
q = c/d^2 is small and fairly stable; take its empirical quantiles to turn d into an LB range, then run the exact
joint fit (scenario_fit.solve) at the low / mid / high LB to get the expected gain over the current joint optimum.

Usage: .venv/bin/python -I experiments/night_eval.py [lo] cand_a.csv cand_b.csv ...
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
from blend import read_log1p  # noqa: E402
from scenario_fit import setup, solve  # noqa: E402

S032 = 0.36087
CALIB = ["cand_m20_zinb.csv", "cand_m20_bins.csv", "cand_m22_zinb.csv", "cand_m23_tweedie.csv", "cand_m24.csv",
         "cand_m21x.csv", "cand_m6_lbm.csv", "cand_m13s16.csv", "cand_m15_a100.csv", "cand_m2_lbm.csv"]

if __name__ == "__main__":
    args = sys.argv[1:]
    lo = float(args.pop(0)) if args and not args[0].endswith(".csv") else -0.3
    t, ids, names, S, P, M, c, = setup()
    ref = read_log1p(ROOT / "submissions" / "032_joint_t259.csv", ids)
    lb = dict(zip(names, S))
    qs = []
    for f in CALIB:
        if f not in lb: continue
        d2 = np.mean((read_log1p(ROOT / "submissions" / f, ids) - ref) ** 2)
        qs.append((S032 ** 2 + d2 - lb[f] ** 2) / 2 / d2)
    qs = np.array(qs)
    qlo, qmid, qhi = np.quantile(qs, [0.1, 0.5, 0.9])
    print(f"calibration q=c/d^2 on {len(qs)} scored models: {np.round(np.sort(qs), 3)} -> q10/50/90 "
          f"{qlo:.3f}/{qmid:.3f}/{qhi:.3f}")
    base, _ = solve(S, P, M, c, lo)
    print(f"current joint optimum (lo {lo}): {base:.5f}")
    rows = []
    for f in args:
        v = read_log1p(ROOT / "submissions" / f, ids)
        d2 = np.mean((v - ref) ** 2)
        est = {k: math.sqrt(S032 ** 2 + d2 * (1 - 2 * q)) for k, q in (("hi", qlo), ("mid", qmid), ("lo", qhi))}
        dd = [np.sqrt(np.mean((v - p) ** 2)) for p in P]; j = int(np.argmin(dd)); dmin = dd[j]
        near = math.sqrt(S[j] ** 2 + dmin ** 2 * (1 - 2 * qmid))   # estimate anchored on the closest scored file
        pn, _ = solve(np.append(S, near), P + [v], M, c, lo)
        g = {}
        for k in ("lo", "mid", "hi"):
            pred, w = solve(np.append(S, est[k]), P + [v], M, c, lo)
            g[k] = (base - pred, w[-1])
        rows.append((f, math.sqrt(d2), dmin, est, g))
        print(f"{f}: d032 {math.sqrt(d2):.4f} dmin {dmin:.4f} | LB est {est['lo']:.5f} / {est['mid']:.5f} / "
              f"{est['hi']:.5f} | joint gain {g['lo'][0]:+.5f} / {g['mid'][0]:+.5f} / {g['hi'][0]:+.5f} "
              f"(w {g['mid'][1]:.3f}) | NEAR {names[j]} -> LB {near:.5f}, gain {base - pn:+.5f}", flush=True)
