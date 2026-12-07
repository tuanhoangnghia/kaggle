"""Own-model blend builder + LB estimate (no submission needed).

Components = own models only. For each component:
  - known LB score (submitted file)                       -> exact
  - unknown: s^2 = s016^2 + d(x,016)^2 + 2*cross, cross in [CROSS_LO, CROSS_HI]
    (cross measured on 4 own models NOT used to build 016: -0.00021 .. -0.00094; mean -0.00042)
Blend MSE is exact given the component scores (PLAN 3.1): sum w s^2 - 1/2 w'D^2w.
Weights: (a) pooled holdout A+T1 (needs holdout preds), (b) LB-formula optimum with estimated scores.
016 is used ONLY to estimate scores of unsubmitted components; never to fit weights or models.

Usage: .venv/bin/python -I experiments/own_blend.py [--write NAME] [--use a|b]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from backtest import truth_mask  # noqa: E402
from blend import blend_mse, dist_matrix, load_test, optimal_weights, read_log1p, rms, write_sub  # noqa: E402
from candidate import test_vector  # noqa: E402

S016 = 0.36410
CROSS = (-0.00094, -0.00042, -0.00021)     # pessimistic, central, optimistic (see JOURNAL 5.36)

# name: (test source, LB score or None, holdout pred dir or None)
COMPONENTS = {
    "M1sel": ("sub:cand_m1sel", 0.37184, "m1_v2"),
    "M7": ("sub:cand_m7", 0.37653, "m7"),
    "M7g": ("sub:cand_m7g", 0.37344, "m7g"),
    "M10": ("sub:cand_m10_dl", 0.37462, "m10_comm9"),
    "M11h": ("sub:cand_m11_hurdle", 0.37252, "m11_hurdle"),
    "M11p": ("sub:cand_m11_plain", 0.37228, "m11_plain"),
}


def add(name, pred_dir, holdout=None):
    COMPONENTS[name] = (f"pred:{pred_dir}", None, holdout or pred_dir)


def vec(src, ids):
    kind, n = src.split(":")
    return read_log1p(ROOT / "submissions" / f"{n}.csv", ids) if kind == "sub" else np.clip(test_vector(n), 0, None)


def main(extra, write=None, use="b"):
    for e in extra:
        add(*e)
    ids = load_test().id.values
    z = read_log1p(ROOT / "submissions" / "016_joint_neural.csv", ids)
    names = list(COMPONENTS)
    V = [vec(COMPONENTS[n][0], ids) for n in names]
    D = dist_matrix(V)
    print(f"{'model':10s} {'LB':>8s} {'d016':>7s} {'est (pess/cent/opt)':>26s}")
    S = {}
    for n, v in zip(names, V):
        lb = COMPONENTS[n][1]
        d = rms(v, z)
        est = [np.sqrt(max(S016 ** 2 + d * d + 2 * c, 0)) for c in CROSS]
        S[n] = [lb] * 3 if lb else est
        print(f"{n:10s} {lb if lb else float('nan'):8.5f} {d:7.4f}   {est[0]:.5f} {est[1]:.5f} {est[2]:.5f}")
    # (a) holdout pooled weights over components with holdout preds
    ho = [n for n in names if COMPONENTS[n][2]]
    Xs, ts = [], []
    for w in ("A", "T1"):
        T, ok = truth_mask(w)
        Xs.append(np.stack([np.load(ROOT / "preds" / COMPONENTS[n][2] / f"{w}.npy")[ok] for n in ho], 1))
        ts.append(T[ok])
    X, t = np.concatenate(Xs), np.concatenate(ts)
    k = len(ho)
    r = minimize(lambda w: np.mean((X @ w - t) ** 2), np.ones(k) / k, bounds=[(0, 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP")
    wa = np.zeros(len(names))
    for n, wi in zip(ho, r.x):
        wa[names.index(n)] = wi
    for w, Xw, tw in zip(("A", "T1"), Xs, ts):
        print(f"  holdout {w}: pooled-weight blend {np.sqrt(np.mean((Xw @ r.x - tw) ** 2)):.5f}")
    # (b) LB-formula optimum using central estimates
    sc = np.array([S[n][1] for n in names])
    wb, _ = optimal_weights(sc, D)
    for lab, w in (("a holdout", wa), ("b formula", wb)):
        p = [np.sqrt(max(blend_mse(w, np.array([S[n][i] for n in names]), D), 0)) for i in range(3)]
        print(f"[{lab}] est LB pess {p[0]:.5f} / central {p[1]:.5f} / opt {p[2]:.5f}  d016 "
              f"{rms(np.clip(sum(wi * v for wi, v in zip(w, V)), 0, None), z):.4f}")
        print("     ", {n: round(float(x), 3) for n, x in zip(names, w) if x > 1e-3})
    if write:
        w = wa if use == "a" else wb
        out = write_sub(np.clip(sum(wi * v for wi, v in zip(w, V)), 0, None), write, ids)
        print("wrote", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    write = args[args.index("--write") + 1] if "--write" in args else None
    use = args[args.index("--use") + 1] if "--use" in args else "b"
    extra = []
    for a in args:
        if a.startswith("+"):
            parts = a[1:].split("=")           # +NAME=preddir[:holdoutdir]
            pd_, _, hd = parts[1].partition(":")
            extra.append((parts[0], pd_, hd or None))
    main(extra, write, use)
