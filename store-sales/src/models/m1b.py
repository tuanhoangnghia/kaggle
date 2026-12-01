"""M1b lag-16 LightGBM (PLAN.md 5.2): every target day t uses features at cutoff t-16 (h=16 only).

Usage: .venv/Scripts/python src/models/m1b.py <window|all> [seeds] [rounds]
"""
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from backtest import score  # noqa: E402
from features import CAT_COLS, EQ0, EQ1, FeatureBuilder  # noqa: E402
from m1 import PARAMS, WINDOWS, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


def rows_h16(fb, c, mask_after=None):
    df = fb.build(c, Ymask_after=mask_after)
    return df[df.h == 16]


def run(window, seeds=(0, 1, 2), rounds=800, name="m1b", first_target="2016-06-01"):
    d = load()
    fc = di(WINDOWS[window])
    P = p16fix(d["P"]) if window == "test" else d["P"]
    fb = FeatureBuilder(d, P=P)
    t0 = time.time()
    parts = []
    for c in range(di(first_target) - 16, fc - 16 + 1):
        if EQ0 <= c <= EQ1 or EQ0 <= c + 16 <= EQ1:
            continue
        parts.append(rows_h16(fb, c, fc))
    tr = pd.concat(parts, ignore_index=True)
    tr = tr[tr._y.notna()]
    te = pd.concat([rows_h16(fb, c) for c in range(fc - 15, fc + 1)], ignore_index=True)
    drop = {"h"}
    feats = [c for c in tr.columns if not c.startswith("_") and c not in drop]
    print(f"[{window}] m1b train rows {len(tr):,} build {time.time() - t0:.0f}s", flush=True)
    ds = lgb.Dataset(tr[feats], tr._y.values, categorical_feature=CAT_COLS, free_raw_data=True)
    del tr
    gc.collect()
    pred = np.zeros(len(te))
    for sd in seeds:
        bst = lgb.train(dict(PARAMS, seed=sd), ds, num_boost_round=rounds)
        pred += bst.predict(te[feats]) / len(seeds)
    M = np.zeros((d["Y"].shape[0], 16), np.float32)
    M[te._s.values, te._t.values - fc - 1] = np.clip(pred, 0, None)
    M, _ = zero_rule(M, d["Y"], fc)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}.npy", M)
    if window != "test":
        print(f"[{window}] {name} RMSLE {score(M, window):.5f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    ns = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    for win in (["A", "T1", "test"] if w == "all" else [w]):
        run(win, seeds=tuple(range(ns)), rounds=rounds)
