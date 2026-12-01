"""M8 top-down hierarchical forecast.

Level 1: store totals (54 series), recursive LightGBM with M7-style features.
Level 2: family share inside each store, from recent history by day-of-week, adjusted for promo.
Prediction (log1p space): log1p( expm1(total_hat[s,t]) * share[s,f,dow(t)] ).

Usage: .venv/Scripts/python src/models/m8.py <window|all>
"""
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from backtest import score  # noqa: E402
from features import EQ0, EQ1  # noqa: E402
from m1 import WINDOWS, zero_rule  # noqa: E402
from m7 import feats_at  # noqa: E402
from panel import DATES, di, load, p16fix  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)


def store_totals(Y, keys):
    st = keys.store_nbr.values
    S = np.unique(st)
    tot = np.full((len(S), Y.shape[1]), np.nan, np.float32)
    for i, s in enumerate(S):
        r = np.where(st == s)[0]
        v = np.expm1(Y[r])
        allnan = np.isnan(v).all(0)
        tot[i] = np.where(allnan, np.nan, np.log1p(np.nansum(v, 0)))
    return S, tot


def run(window, rounds=600, leaves=31, name="m8", share_weeks=8, promo_beta=None, seeds=(0, 1, 2),
        first="2015-06-01", p16="d23"):
    d = load()
    Y, keys = d["Y"], d["keys"]
    P = p16fix(d["P"], p16) if window == "test" and p16 else d["P"]
    fc = di(WINDOWS[window])
    t0 = time.time()
    S, T = store_totals(Y, keys)
    T = T.copy()
    T[:, fc + 1:] = np.nan
    st_rows = [np.where(keys.store_nbr.values == s)[0] for s in S]
    lPs = np.stack([np.log1p(P[r].sum(0)) for r in st_rows])
    hol = d["HOL"][S - 1]
    sidx = (S - 1).astype(int)
    train_t = [t for t in range(di(first), fc + 1) if not (EQ0 <= t <= EQ1)]
    X = np.vstack([feats_at(T, lPs, hol, d["OIL"], sidx, t) for t in train_t])
    y = np.concatenate([T[:, t] for t in train_t])
    ok = ~np.isnan(y)
    ds = lgb.Dataset(X[ok], y[ok], categorical_feature=[0], free_raw_data=True)
    prm = dict(objective="regression", learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=30,
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
               num_threads=18, verbose=-1)
    bsts = [lgb.train(dict(prm, seed=s), ds, num_boost_round=rounds) for s in seeds]
    That = np.zeros((len(S), 16), np.float32)
    for h in range(16):
        t = fc + 1 + h
        p = np.mean([b.predict(feats_at(T, lPs, hol, d["OIL"], sidx, t)) for b in bsts], 0)
        T[:, t] = p
        That[:, h] = p

    # level 2: shares by day-of-week over the last `share_weeks` weeks
    M = np.zeros((Y.shape[0], 16), np.float32)
    lP = np.log1p(P)
    for i, r in enumerate(st_rows):
        lo = fc - 7 * share_weeks + 1
        v = np.expm1(Y[r, lo:fc + 1])                      # (nf, days)
        tot = np.nansum(v, 0)
        dows = DATES[lo:fc + 1].day_of_week.values
        for h in range(16):
            t = fc + 1 + h
            m = dows == DATES[t].day_of_week
            sh = np.nansum(v[:, m], 1) / max(np.nansum(tot[m]), 1e-6)
            if promo_beta is not None:
                # promo uplift relative to the family's recent average promo level
                rel = lP[r, t] - np.nanmean(lP[r, lo:fc + 1], 1)
                sh = sh * np.exp(promo_beta * rel)
                sh = sh / max(sh.sum(), 1e-9) * min(1.0, 1.0)
            M[r, h] = np.log1p(np.expm1(That[i, h]) * sh)
    M = np.clip(np.nan_to_num(M), 0, None)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)
    M, _ = zero_rule(M, Y, fc)
    np.save(out / f"{window}.npy", M)
    msg = f"[{window}] {name} {time.time() - t0:.0f}s"
    if window != "test":
        msg += f" RMSLE {score(M, window):.5f}"
    print(msg, flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    for win in (["A", "T1", "test"] if w == "all" else [w]):
        run(win)
