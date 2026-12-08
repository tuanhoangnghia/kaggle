"""Structured (dense) probe vectors, like the LB-measured "anchors" of public notebooks.

Builds candidate vectors v (1782 series x 16 days) from data known at the forecast origin, reports a
holdout analog of their value (gain in MSE of the own-model blend residual after removing per-family and
per-day means, which existing probes already cover), and saves the TEST vectors (load_test order) to
logs/probe_vectors/<name>.npy for `src/probe_groups.py vec`.

Usage: .venv/bin/python -I experiments/vec_probes.py [--save]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from backtest import truth_mask  # noqa: E402
from blend import load_test, read_log1p  # noqa: E402
from multiwindow import simplex  # noqa: E402
from panel import di, load  # noqa: E402

WIN = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "test": "2017-08-15"}
BASE_MODELS = ["m1_v2", "m7", "m7g", "m12", "h_500k_bs", "m10_c4", "m14x_400k", "m16", "m17"]


def vectors(d, fc, base):
    """dict name -> (1782 x 16) vector; base = (1782 x 16) log1p forecast used for level-type vectors."""
    Y = d["Y"]; P = d["P"]; k = d["keys"]; st = d["stores"].set_index("store_nbr")
    n, H = base.shape
    h = np.tile(np.arange(H), (n, 1)).astype(float)
    hs = (h - 7.5) / 7.5
    lp = np.log1p(P[:, fc + 1:fc + 17].astype(float))
    lvl = base.copy()
    z = (lvl - lvl.mean()) / lvl.std()
    hist = np.nan_to_num(Y[:, fc - 27:fc + 1])
    x = np.arange(28) - 13.5
    slope = (hist * x).sum(1) / (x * x).sum()                       # per-day log slope, last 28 days
    lvl28 = hist.mean(1)
    yr = np.nan_to_num(Y[:, fc + 1 - 364:fc + 17 - 364]) - np.nan_to_num(Y[:, fc - 27 - 364:fc + 1 - 364]).mean(1, keepdims=True)
    stype = st.loc[k.store_nbr, "type"].values
    city = st.loc[k.store_nbr, "city"].values
    V = {
        "hslope": hs,
        "promo": lp - lp.mean(),
        "promo_x_h": (lp - lp.mean()) * hs,
        "level": np.clip(z, -2, 2) / 2,
        "level_x_h": np.clip(z, -2, 2) / 2 * hs,
        "low": ((base > 0) & (base < 1.0)).astype(float),
        "trend_x_h": np.clip(slope / 0.02, -1, 1)[:, None] * (h + 1) / 16,
        "lastyear": np.clip(yr / 2, -1, 1),
        "dormant": ((lvl28 < 0.3)[:, None] & (base > 0)).astype(float),
    }
    for ty in sorted(set(stype)):
        V[f"type{ty}"] = (stype == ty).astype(float)[:, None] * np.ones(H)
    for c in ("Quito", "Guayaquil"):
        V[f"city{c}"] = (city == c).astype(float)[:, None] * np.ones(H)
    return V


def holdout_value(d):
    fam = d["keys"].family.values
    res = {}
    for w in ("A", "B", "T1", "T2"):
        T, ok = truth_mask(w)
        X = np.stack([np.load(ROOT / "preds" / m / f"{w}.npy") for m in BASE_MODELS], -1)
        wt = simplex(X[ok], T[ok]); B = X @ wt
        R = np.where(ok, T - B, 0.0)
        # remove per-family and per-day means (covered by existing probes)
        for _ in range(3):
            for f in np.unique(fam):
                m = fam == f; R[m] -= np.where(ok[m], R[m], 0).sum() / ok[m].sum() * ok[m]
            R -= (R.sum(0) / ok.sum(0))[None] * ok
        V = vectors(d, di(WIN[w]), B)
        N = ok.sum()
        for nm, v in V.items():
            v = np.where(ok, v, 0.0)
            for _ in range(3):                                  # project out family/day means of v too
                for f in np.unique(fam):
                    m = fam == f; v[m] -= v[m].sum() / ok[m].sum() * ok[m]
                v -= (v.sum(0) / ok.sum(0))[None] * ok
            vv = (v * v).sum()
            res.setdefault(nm, []).append(((v * R).sum()) ** 2 / vv / N if vv > 0 else 0.0)
    return res


if __name__ == "__main__":
    d = load()
    res = holdout_value(d)
    df = pd.DataFrame({nm: v for nm, v in res.items()}, index=["A", "B", "T1", "T2"]).T * 1e5
    df["mean"] = df.mean(1)
    print("holdout analog gain (MSE x1e5) after removing family/day means:")
    print(df.sort_values("mean", ascending=False).round(2).to_string())
    if "--save" in sys.argv:
        t = load_test(); ids = t.id.values
        base = read_log1p(ROOT / "submissions" / "008_OWN3_holdoutw.csv", ids)
        sid = {(s, f): i for i, (s, f) in enumerate(zip(d["keys"].store_nbr, d["keys"].family))}
        r = np.array([sid[(s, f)] for s, f in zip(t.store_nbr, t.family)])
        c = (t.date - t.date.min()).dt.days.values
        Bm = np.zeros((len(d["keys"]), 16)); Bm[r, c] = base
        V = vectors(d, di(WIN["test"]), Bm)
        out = ROOT / "logs" / "probe_vectors"; out.mkdir(parents=True, exist_ok=True)
        for nm, v in V.items():
            np.save(out / f"{nm}.npy", v[r, c].astype(float))
        print("saved", len(V), "test vectors to", out)
