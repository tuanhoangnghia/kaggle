"""M26 - NON-DL: per-series damped additive Holt-Winters (ETS(A,Ad,A), weekly season) on log1p sales.

Vectorized over all 1782 series AND a parameter grid; each series picks its own (alpha, beta, gamma, phi) by
in-sample h-step-ahead error (h = 1..16 averaged at a few origins is too slow; we use 1-step SSE over the fit span
plus a 16-step check on the last 16 days of the span). Missing days (NaN) are filled by the one-step forecast
(zero error -> no state update). Optional promo uplift: per-family regression of 16-step residual on
log1p(promo) - log1p(mean recent promo), fitted on the last 16 days of the span.

Usage: .venv/bin/python -I src/models/m26.py <window> [--span 364] [--name m26]
Writes preds/<name>/<window>.npy (1782 x 16 log1p; zero rule applied).
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from m1 import WINDOWS, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

GRID = list(itertools.product([0.03, 0.08, 0.15, 0.3, 0.5], [0.0, 0.01, 0.04], [0.05, 0.12, 0.25, 0.4],
                              [0.8, 0.9, 0.98]))


def hw(y, a, b, g, ph, H=16):
    """y: (S, T) with NaN; params (K,) -> returns 1-step SSE (K, S), forecasts (K, S, H)."""
    S, T = y.shape
    a, b, g, ph = (np.asarray(v, np.float64)[:, None] for v in (a, b, g, ph))
    K = a.shape[0]
    first = np.nan_to_num(y[:, :7])
    lev = np.broadcast_to(first.mean(1), (K, S)).copy()
    tr = np.zeros((K, S))
    sea = np.broadcast_to((first - first.mean(1, keepdims=True)).T[:, None, :], (7, K, S)).copy()
    sse = np.zeros((K, S)); cnt = np.zeros(S)
    for t in range(7, T):
        s = sea[t % 7]
        yhat = lev + ph * tr + s
        obs = y[:, t]
        ok = ~np.isnan(obs)
        e = np.where(ok, np.nan_to_num(obs) - yhat, 0.0)
        if t >= 35:
            sse += e ** 2; cnt += ok
        nl = lev + ph * tr + a * e
        tr = ph * tr + a * b * e
        sea[t % 7] = s + g * e
        lev = nl
    fc = np.zeros((K, S, H)); damp = np.zeros_like(ph)
    for h in range(1, H + 1):
        damp = damp + ph ** h
        fc[:, :, h - 1] = lev + damp * tr + sea[(T + h - 1) % 7]
    return sse / np.maximum(cnt, 1), fc


def run(window, span=364, name="m26"):
    d = load(); Y = d["Y"].astype(np.float64); fc_ = di(WINDOWS[window])
    a, b, g, ph = map(np.array, zip(*GRID))
    # model selection: fit on span ending 16 days earlier, score the 16-step forecast; then refit to fc_
    y_sel = Y[:, fc_ - 16 - span + 1:fc_ - 16 + 1]
    _, f_sel = hw(y_sel, a, b, g, ph)
    tru = Y[:, fc_ - 15:fc_ + 1]
    err = np.nanmean((f_sel - tru[None]) ** 2, axis=2)                     # (K, S)
    sse, _ = hw(Y[:, fc_ - 16 - span + 1:fc_ - 16 + 1], a, b, g, ph)
    score = np.nan_to_num(err, nan=1e9) + 0.5 * sse                       # 16-step check + 1-step fit
    k = np.argmin(score, axis=0)
    _, f = hw(Y[:, fc_ - span + 1:fc_ + 1], a, b, g, ph)
    pred = f[k, np.arange(Y.shape[0])]
    pred = np.clip(pred, 0, None).astype(np.float32)
    pred, _ = zero_rule(pred, d["Y"], fc_)
    out = ROOT / "preds" / name; out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}.npy", pred)
    print(f"[{window}] param picks: alpha {np.bincount(np.searchsorted([0.03,0.08,0.15,0.3,0.5], a[k]))}",
          flush=True)
    if window != "test":
        truth = d["Y"][:, fc_ + 1:fc_ + 17]; ok = ~np.isnan(truth)
        print(f"[{window}] {name} RMSLE {np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)):.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--span", type=int, default=364)
    ap.add_argument("--name", default="m26")
    a_ = ap.parse_args()
    run(a_.window, a_.span, a_.name)
