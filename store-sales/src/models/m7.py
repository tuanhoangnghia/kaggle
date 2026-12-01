"""M7 recursive one-step LightGBM per family (Darts-style, own implementation).

For each family: one global model over its 54 store series. Target y[t] (log1p).
Features: target lags, lagged rolling means, promo around t (future known), calendar, holidays, oil, store.
Forecast: recursive day by day over the 16-day horizon.

Usage: .venv/Scripts/python src/models/m7.py <window|all> [rounds] [leaves]
"""
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from backtest import score  # noqa: E402
from features import EQ0, EQ1  # noqa: E402
from m1 import WINDOWS, zero_rule  # noqa: E402
from panel import DATES, di, load, p16fix  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
LAGS = list(range(1, 22)) + [28, 35, 42, 49, 56, 63, 364]
ROLLS = (7, 14, 28, 56)
PROMO_OFF = (-2, -1, 0, 1, 2)
CAL = np.stack([DATES.day_of_week.values, DATES.day.values, DATES.month.values, DATES.day_of_year.values,
                ((DATES.day == 15) | DATES.is_month_end).astype(int), np.isin(DATES.day, (1, 16)).astype(int)],
               1).astype(np.float32)


def feats_at(Yf, lPf, hol, oil, st, t):
    """Feature matrix for all series of one family at target day index t (uses Yf[:, <t] only)."""
    n = Yf.shape[0]
    cols = [st[:, None].astype(np.float32)]
    cols.append(Yf[:, [t - k for k in LAGS]])
    for w in ROLLS:
        cols.append(np.nanmean(Yf[:, t - w:t], 1, keepdims=True))
    cols.append(np.nanstd(Yf[:, t - 14:t], 1, keepdims=True))
    T = Yf.shape[1]
    cols.append(lPf[:, [min(max(t + o, 0), T - 1) for o in PROMO_OFF]])
    cols.append(lPf[:, t:t + 1] - np.nanmean(lPf[:, t - 28:t], 1, keepdims=True))
    cols.append(np.repeat(CAL[t][None, :], n, 0))
    cols.append(hol[:, t, :].astype(np.float32))
    cols.append(np.full((n, 1), oil[t], np.float32))
    return np.hstack(cols).astype(np.float32)


def run(window, rounds=500, leaves=63, name="m7", first="2015-06-01", seeds=(0,), p16="d23", per_family=True,
        min_leaf=50, group=None, resid=False):
    d = load()
    Y, keys = d["Y"], d["keys"]
    P = p16fix(d["P"], p16) if window == "test" and p16 else d["P"]
    lP = np.log1p(P)
    fc = di(WINDOWS[window])
    prm = dict(objective="regression", learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=min_leaf,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
               num_threads=12, verbose=-1)
    M = np.zeros((Y.shape[0], 16), np.float32)
    t0 = time.time()
    train_t = [t for t in range(di(first), fc + 1) if not (EQ0 <= t <= EQ1)]
    famc = pd.Categorical(keys.family).codes.astype(np.float32)
    group = group or ("family" if per_family else "all")
    if group == "all":
        groups = [np.arange(len(keys))]
    else:
        col = keys[group].values
        groups = [np.where(col == g)[0] for g in np.unique(col)]
    for rows in groups:
        fcol = famc[rows][:, None]

        def fx(t):
            return np.hstack([fcol, feats_at(Yf, lPf, hol, d["OIL"], st, t)])
        st = keys.store_nbr.values[rows] - 1
        Yf = Y[rows].copy()
        Yf[:, fc + 1:] = np.nan
        lPf, hol = lP[rows], d["HOL"][st]
        X = np.vstack([fx(t) for t in train_t])
        y = np.concatenate([Yf[:, t] for t in train_t])
        if resid:
            y = y - np.concatenate([np.nanmean(Yf[:, t - 7:t], 1) for t in train_t])
        ok = ~np.isnan(y)
        ds = lgb.Dataset(X[ok], y[ok], categorical_feature=[0, 1], free_raw_data=True)
        bsts = [lgb.train(dict(prm, seed=s), ds, num_boost_round=rounds) for s in seeds]
        for h in range(16):
            t = fc + 1 + h
            Xt = fx(t)
            p = np.mean([b.predict(Xt) for b in bsts], 0)
            if resid:
                p = p + np.nan_to_num(np.nanmean(Yf[:, t - 7:t], 1))
            p = np.clip(p, 0, None)
            Yf[:, t] = p
            M[rows, h] = p
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)  # before zero rule
    M, _ = zero_rule(M, Y, fc)
    np.save(out / f"{window}.npy", M)
    msg = f"[{window}] {name} {time.time() - t0:.0f}s"
    if window != "test":
        msg += f" RMSLE {score(M, window):.5f}"
    print(msg, flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    leaves = int(sys.argv[3]) if len(sys.argv) > 3 else 63
    for win in (["A", "T1", "test"] if w == "all" else [w]):
        run(win, rounds, leaves)
