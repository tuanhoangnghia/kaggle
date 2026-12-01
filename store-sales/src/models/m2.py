"""M2 ridge per family (PLAN.md 5.3). 33 models, last 224 days, 54 stores pooled.

Usage: .venv/Scripts/python src/models/m2.py <window|all> [alpha] [days]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from features import EQ0, EQ1  # noqa: E402
from backtest import score  # noqa: E402
from m1 import WINDOWS, zero_rule  # noqa: E402
from panel import DATES, di, load, p16fix  # noqa: E402


def design(stores_idx, ts, P_rows_rel, hol, fc=None, days=None, trend=False):
    """stores_idx: (n,) 0..53 ; ts: (n,) day idx ; P_rows_rel: (n,) ; hol: (n,7)"""
    n = len(ts)
    dts = DATES[ts]
    dow = dts.day_of_week.values
    X_level = np.zeros((n, 54))
    X_level[np.arange(n), stores_idx] = 1
    X_dow = np.zeros((n, 54 * 6))
    m = dow > 0
    X_dow[np.arange(n)[m], stores_idx[m] * 6 + dow[m] - 1] = 1
    day = dts.day.values
    cal = np.stack([(day == 15) | dts.is_month_end, np.isin(day, (1, 16)), day <= 5], 1).astype(float)
    X = np.hstack([X_level, X_dow, cal, hol.astype(float), P_rows_rel[:, None]])
    pen = np.r_[np.full(54, 1e-6), np.ones(X.shape[1] - 54)]
    if trend:
        X_tr = np.zeros((n, 54))
        X_tr[np.arange(n), stores_idx] = (ts - fc) / days
        X = np.hstack([X, X_tr])
        pen = np.r_[pen, np.ones(54)]
    return X, pen


def run(window, alpha=30.0, days=224, name="m2", p16="d23", trend=False, halflife=None):
    d = load()
    Y, HOL = d["Y"], d["HOL"]
    P = p16fix(d["P"], p16) if window == "test" and p16 else d["P"]
    keys = d["keys"]
    fc = di(WINDOWS[window])
    tr_t = np.arange(fc - days + 1, fc + 1)
    tr_t = tr_t[~((tr_t >= EQ0) & (tr_t <= EQ1))]
    te_t = np.arange(fc + 1, fc + 17)
    lP = np.log1p(P)
    M = np.zeros((Y.shape[0], 16), np.float32)
    for fam in keys.family.unique():
        rows = np.where(keys.family.values == fam)[0]
        st = keys.store_nbr.values[rows] - 1
        pmean = lP[rows][:, tr_t].mean(1)

        def block(ts):
            S = np.repeat(st, len(ts))
            T = np.tile(ts, len(rows))
            R = np.repeat(np.arange(len(rows)), len(ts))
            prel = lP[rows[R], T] - pmean[R]
            return S, T, R, prel, HOL[S, T, :]

        S, T, R, prel, hol = block(tr_t)
        y = Y[rows[R], T]
        ok = ~np.isnan(y)
        X, pen = design(S[ok], T[ok], prel[ok], hol[ok], fc, days, trend)
        wt = np.ones(len(X)) if halflife is None else 0.5 ** ((fc - T[ok]) / halflife)
        XtW = X.T * wt
        G = XtW @ X
        A = G + np.diag(pen * alpha)
        A[np.arange(54), np.arange(54)] = G[np.arange(54), np.arange(54)] + 1e-6
        beta = np.linalg.solve(A, XtW @ y[ok])
        S, T, R, prel, hol = block(te_t)
        Xt, _ = design(S, T, prel, hol, fc, days, trend)
        M[rows[R], T - fc - 1] = np.clip(Xt @ beta, 0, None)
    M, dead = zero_rule(M, Y, fc)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}.npy", M)
    if window != "test":
        sc = score(M, window)
        print(f"[{window}] {name} alpha={alpha} days={days} trend={trend} hl={halflife} RMSLE {sc:.5f}", flush=True)
        return sc


if __name__ == "__main__":
    w = sys.argv[1]
    alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    days = int(sys.argv[3]) if len(sys.argv) > 3 else 224
    for win in (["A", "B", "T1", "T2", "test"] if w == "all" else [w]):
        run(win, alpha, days)
