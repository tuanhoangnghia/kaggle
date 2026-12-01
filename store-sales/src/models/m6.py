"""M6 CatBoost on M1 features (PLAN.md 5.6).

Usage: .venv/Scripts/python src/models/m6.py <window> [iterations] [gpu|cpu]
"""
import gc
import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from backtest import score  # noqa: E402
from features import CAT_COLS, FeatureBuilder, make_train  # noqa: E402
from m1 import WINDOWS, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


def run(window, iterations=1500, device="gpu", name="m6"):
    d = load()
    fc = di(WINDOWS[window])
    P = p16fix(d["P"]) if window == "test" else d["P"]
    fb = FeatureBuilder(d, P=P)
    t0 = time.time()
    tr = make_train(fb, fc)
    te = fb.build(fc)
    feats = [c for c in tr.columns if not c.startswith("_")]
    for c in CAT_COLS:
        tr[c] = tr[c].astype(np.int32)
        te[c] = te[c].astype(np.int32)
    pool = Pool(tr[feats], tr._y.values, cat_features=CAT_COLS)
    del tr
    gc.collect()
    prm = dict(depth=8, learning_rate=0.05, iterations=iterations, l2_leaf_reg=3, loss_function="RMSE",
               random_seed=0, verbose=250, thread_count=18)
    if device == "gpu":
        prm.update(task_type="GPU", border_count=128, gpu_ram_part=0.85)
    m = CatBoostRegressor(**prm)
    m.fit(pool)
    pred = m.predict(Pool(te[feats], cat_features=CAT_COLS))
    M = np.zeros((d["Y"].shape[0], 16), np.float32)
    M[te._s.values, te._t.values - fc - 1] = np.clip(pred, 0, None)
    M, _ = zero_rule(M, d["Y"], fc)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}.npy", M)
    msg = f"[{window}] {name} {time.time() - t0:.0f}s"
    if window != "test":
        msg += f" RMSLE {score(M, window):.5f}"
    print(msg, flush=True)


if __name__ == "__main__":
    w = sys.argv[1]
    it = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    dev = sys.argv[3] if len(sys.argv) > 3 else "gpu"
    for win in (["A", "test"] if w == "all" else [w]):
        run(win, it, dev)
