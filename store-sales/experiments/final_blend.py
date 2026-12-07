"""Final own-model blend: exact LB formula with known LB scores + calibrated estimates for new models.

Score of a new model = 4-window holdout MSE mapped to LB by the linear fit in lb_calib.py
(6 models with known LB, residual ~0.0003). 016 is used only to print a distance, never to fit.
Weights: (w4) simplex fit on all 4 holdout windows; (wf) LB-formula optimum on the test distances.

Usage: .venv/bin/python -I experiments/final_blend.py [--write NAME] [--use w4|wf|mix] [--drop A,B]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from backtest import truth_mask  # noqa: E402
from blend import blend_mse, dist_matrix, load_test, optimal_weights, read_log1p, rms, write_sub  # noqa: E402
from candidate import test_vector  # noqa: E402

WIN = ("A", "B", "T1", "T2")
KNOWN = {"m1_v2": 0.37184, "m7": 0.37653, "m7g": 0.37344, "h_500k_bs": 0.37053,
         "m11_hurdle": 0.37252, "m11_plain": 0.37228}
# name: (test source, holdout dir, DL?)
COMP = {
    "M1sel": ("sub:cand_m1sel", "m1_v2", 0),
    "M7": ("sub:cand_m7", "m7", 0),
    "M7g": ("sub:cand_m7g", "m7g", 0),
    "M11big": ("pred:m11big64", "h_500k_bs", 1),
    "M11h": ("sub:cand_m11_hurdle", "m11_hurdle", 1),
    "M11p": ("sub:cand_m11_plain", "m11_plain", 1),
    "M10": ("sub:cand_m10_dl", "m10_c4", 1),
    "M14big": ("sub:cand_m14_big", "m14_both", 1),
    "M14h4": ("pred:m14h_400k", "m14h_400k", 1),
    "M14x": ("sub:cand_m14x_400k", "m14x_400k", 1),
    "M16": ("pred:m16", "m16", 1),
    "M16L56": ("pred:m16L56", "m16L56", 1),
    "M12": ("sub:cand_m12_lgb", "m12", 0),
    "M17": ("pred:m17", "m17", 1),
}
LBSUB = {"M14x": 0.37117, "M1sel": 0.37184, "M7": 0.37653, "M7g": 0.37344, "M11big": 0.37053, "M11h": 0.37252,
         "M11p": 0.37228, "M10": 0.37462}


def available(n):
    src, hd, _ = COMP[n]
    kind, p = src.split(":")
    ok = (ROOT / "submissions" / f"{p}.csv").exists() if kind == "sub" else (ROOT / "preds" / p / "test.npy").exists()
    return ok and all((ROOT / "preds" / hd / f"{w}.npy").exists() for w in WIN)


def main():
    a = sys.argv[1:]
    drop = set(a[a.index("--drop") + 1].split(",")) if "--drop" in a else set()
    write = a[a.index("--write") + 1] if "--write" in a else None
    use = a[a.index("--use") + 1] if "--use" in a else "wf"
    TM = {w: truth_mask(w) for w in WIN}
    hmse = lambda d: np.array([np.mean((np.load(ROOT / "preds" / d / f"{w}.npy")[TM[w][1]] - TM[w][0][TM[w][1]]) ** 2) for w in WIN])
    x = np.array([hmse(n).mean() for n in KNOWN])
    ca, cb = np.polyfit(x, np.array(list(KNOWN.values())) ** 2, 1)
    names = [n for n in COMP if n not in drop and available(n)]
    ids = load_test().id.values
    z = read_log1p(ROOT / "submissions" / "016_joint_neural.csv", ids)
    V = []
    for n in names:
        kind, p = COMP[n][0].split(":")
        V.append(read_log1p(ROOT / "submissions" / f"{p}.csv", ids) if kind == "sub" else np.clip(test_vector(p), 0, None))
    D = dist_matrix(V)
    S = np.array([LBSUB.get(n) or np.sqrt(ca * hmse(COMP[n][1]).mean() + cb) for n in names])
    for n, s in zip(names, S):
        print(f"  {n:8s} {'LB ' if n in LBSUB else 'est'} {s:.5f}  {'DL' if COMP[n][2] else 'non-DL'}")
    # 4-window simplex weights
    X = np.concatenate([np.stack([np.load(ROOT / "preds" / COMP[n][1] / f"{w}.npy")[TM[w][1]] for n in names], 1) for w in WIN])
    t = np.concatenate([TM[w][0][TM[w][1]] for w in WIN])
    k = len(names)
    r = minimize(lambda w: np.mean((X @ w - t) ** 2), np.ones(k) / k, bounds=[(0, 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    w4 = r.x
    wf, _ = optimal_weights(S, D)
    W = {"w4": w4, "wf": wf, "mix": (w4 + wf) / 2}
    for lab, w in W.items():
        p = [np.sqrt(max(blend_mse(w, S + dlt * (~np.isin(names, list(LBSUB))), D), 0)) for dlt in (0.0003, 0, -0.0003)]
        dl = sum(wi for wi, n in zip(w, names) if COMP[n][2])
        print(f"[{lab}] est LB {p[1]:.5f} (range {p[2]:.5f}-{p[0]:.5f})  DL share {dl:.2f}  d016 "
              f"{rms(np.clip(sum(wi * v for wi, v in zip(w, V)), 0, None), z):.4f}")
        print("     ", {n: round(float(q), 3) for n, q in zip(names, w) if q > 1e-3})
    if write:
        w = W[use]
        print("wrote", write_sub(np.clip(sum(wi * v for wi, v in zip(w, V)), 0, None), write, ids))
        np.save(ROOT / "logs" / f"{write.split('_')[0]}_weights.npy", w)


if __name__ == "__main__":
    main()
