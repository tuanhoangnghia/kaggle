"""M21 - non-DL, non-tree model: per-series hierarchical empirical-Bayes ridge with a local-level spline.

For each of the 1782 series, a weighted linear regression of log1p(sales) on known-in-advance regressors
is fitted on the last `span` days <= fc (recency weights, half-life `hl` days; closed/NaN days dropped):
    continuous piecewise-linear local level (knots every `kn` days, random-walk penalty `rw` x residual var,
    flat after fc), day-of-week dummies, `nfour` annual Fourier pairs, payday / month-start flags,
    store-resolved holiday flags, Christmas / New-year flags, log1p(promo) and promo>0, and a last-year
    seasonal deviation (`ly`).
Data cleaning for the fit only: zero runs >= `zrun` days, family-wide zero days (`fz`, v3 rule) and
low-level regimes more than `brk` below the last 91 days (e.g. PRODUCE before 2015-06) are treated as missing.
Hierarchy (empirical Bayes): stage 1 = light ridge per series -> coefficients b_s, residual var s2_s;
prior mean = volume-weighted family mean (+ `store_prior` x store deviation for dow/holiday/payday);
prior var tau2 = between-series variance minus mean sampling variance; stage 2 = posterior mean with
penalty s2_s / (tau2 x `eb_mult`) shrinking each series toward its prior.
Local level correction: + `lvl` x EWMA(residuals, half-life `lvl_hl`) x `lvl_damp`^h.
Optional: `ets` = weight of a vectorised Holt-Winters (damped trend, weekly season) fitted on the
regressor-adjusted series (grid-searched per family); `huber` IRLS; `level=trend` (intercept+trend).

Usage: .venv/bin/python -I src/models/m21.py <A|B|T1|T2|test|all> [--name m21] [--hl 240] ...
       .venv/bin/python -I src/models/m21.py blend --name m21     (blend evaluation vs m1_v2 + h_500k_bs)
Writes preds/<name>/<window>_raw.npy and <window>.npy (1782 x 16 log1p; zero rule applied).
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from panel import DATES, di, load, p16fix  # noqa: E402

# same as m11.py (copied: m11 imports torch)
WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15",
           "test": "2017-08-15"}
EXCLUDE = {"B": [18, 25]}
H = 16


def zero_rule(pred, Y, c, days=21):
    dead = np.nansum(np.nan_to_num(Y[:, c - days + 1:c + 1]), axis=1) == 0
    pred = pred.copy()
    pred[dead] = 0
    return pred, dead


# ----------------------------------------------------------------------------- design
def lastyear(Y, t, a=367, b=361, ba=395, bb=368):
    """Seasonal deviation one year back: mean(Y[t-a..t-b]) - mean(Y[t-ba..t-bb]) per series (S, len(t))."""
    Z = np.nan_to_num(Y).astype(np.float64)
    C = np.concatenate([np.zeros((len(Z), 1)), np.cumsum(Z, 1)], 1)
    N = np.concatenate([np.zeros((len(Z), 1)), np.cumsum(~np.isnan(Y), 1)], 1)

    def mean(lo, hi):           # inclusive day indices lo..hi (arrays)
        lo, hi = np.maximum(lo, 0), np.maximum(hi, 0)
        n = N[:, hi + 1] - N[:, lo]
        return (C[:, hi + 1] - C[:, lo]) / np.maximum(n, 1), n

    m1, n1 = mean(t - a, t - b)
    m0, n0 = mean(t - ba, t - bb)
    return np.where((n1 >= 3) & (n0 >= 10), m1 - m0, 0.0)


def design(dd, P, t0, t1, fc, nfour=4, payday=True, xmas=True, level="spline", kn=28, ly=False):
    """Regressors for days t0..t1 (inclusive) -> X (S, T, K) float64, names, group per column."""
    keys = dd["keys"]
    S = len(keys)
    t = np.arange(t0, t1 + 1)
    T = len(t)
    dates = DATES[t]
    cols, names, grp = [], [], []

    def add(v, name, g):
        v = np.asarray(v, np.float64)
        cols.append(np.broadcast_to(v, (S, T)) if v.ndim == 1 else v)
        names.append(name)
        grp.append(g)

    if level == "trend":
        add(np.ones(T), "icpt", "icpt")
        add((t - fc) / 365.0, "trend", "trend")
    else:
        # continuous piecewise-linear local level: hat functions at knots fc, fc-kn, ...; flat after fc
        knots = np.arange(fc, t0 - kn, -kn)
        tt = np.minimum(t, fc).astype(np.float64)
        tt = np.maximum(tt, knots[-1])
        for j, k in enumerate(knots):
            add(np.clip(1 - np.abs(tt - k) / kn, 0, None), f"lv{j}", "level")
    dow = dates.day_of_week.values
    for k in range(1, 7):
        add(dow == k, f"dow{k}", "dow")
    doy = dates.day_of_year.values / 365.25
    for k in range(1, nfour + 1):
        add(np.sin(2 * np.pi * k * doy), f"s{k}", "four")
        add(np.cos(2 * np.pi * k * doy), f"c{k}", "four")
    if payday:
        dom = dates.day.values
        add(dom == 15, "d15", "pay")
        add(dom == 16, "d16", "pay")
        add(dates.is_month_end, "dlast", "pay")
        add(dom == 1, "d1", "pay")
        add(dom == 2, "d2", "pay")
        add(np.sin(2 * np.pi * dom / dates.days_in_month.values), "ms", "pay")
        add(np.cos(2 * np.pi * dom / dates.days_in_month.values), "mc", "pay")
    if xmas:
        m, dm = dates.month.values, dates.day.values
        for d0 in (21, 22, 23, 24):
            add((m == 12) & (dm == d0), f"x{d0}", "xmas")
        add((m == 12) & (dm >= 26), "x26", "xmas")
        add((m == 12) & (dm >= 10) & (dm <= 20), "x1020", "xmas")
        add((m == 1) & (dm <= 3), "jan", "xmas")
    st = keys.store_nbr.values - 1
    HOL = dd["HOL"][:, t].astype(np.float64)          # (54, T, 7)
    add(HOL[st, :, 0], "hol_nat", "hol")
    add(np.clip(HOL[st, :, 1] + HOL[st, :, 2], 0, 1), "hol_loc", "hol")
    add(np.clip(HOL[st, :, 3] + HOL[st, :, 4], 0, 1), "hol_bra", "hol")
    add(HOL[st, :, 5], "workday", "hol")
    add(HOL[st, :, 6], "event", "hol")
    lp = np.log1p(P[:, t].astype(np.float64))
    add(lp, "lpromo", "promo")
    add(lp > 0, "promo_on", "promo")
    if ly:
        add(lastyear(dd["Y"], t), "ly", "ly")
    X = np.stack([np.ascontiguousarray(c, np.float64) for c in cols], axis=-1)   # (S, T, K)
    return X, names, np.array(grp)


def mask_zero_runs(Y, t0, t1, zrun):
    """Copy of Y[:, t0:t1+1] with zero runs of length >= zrun set to NaN (missing records / out of assortment)."""
    y = Y[:, t0:t1 + 1].astype(np.float64)
    if not zrun:
        return y
    z = np.nan_to_num(y, nan=-1.0) == 0                          # NaN days break nothing: treat as non-zero
    S, T = z.shape
    zi = z.astype(np.int8)
    d = np.diff(np.concatenate([np.zeros((S, 1), np.int8), zi, np.zeros((S, 1), np.int8)], 1), axis=1)
    rs, cs = np.where(d == 1)
    re, ce = np.where(d == -1)                                   # same order: row-major, starts/ends alternate
    long_ = (ce - cs) >= zrun
    for r, a, e in zip(rs[long_], cs[long_], ce[long_]):
        y[r, a:e] = np.nan
    return y


def mask_family_zero_days(y, fam, thr=1.0):
    """In-place: days where a family sells nothing in ANY open store while its 28-day mean log is > thr
    (missing national records, Sunday liquor ban until 2016, election dry laws) -> NaN (same rule as panel v3)."""
    for f in np.unique(fam):
        r = np.where(fam == f)[0]
        act = np.nan_to_num(y[r])
        open_ = ~np.isnan(y[r])
        allzero = (act.sum(0) == 0) & (open_.sum(0) > 0)
        norm = pd.Series(act.mean(0)).rolling(28, min_periods=7).mean().shift(1).values
        days = np.where(allzero & (norm > thr))[0]
        y[np.ix_(r, days)] = np.nan
    return y


def mask_breaks(y, brk, win=28, ref=91):
    """In-place: structural breaks. Mask every day up to the last day whose trailing `win`-day mean differs
    is below the mean of the last `ref` days by more than `brk` (log units), e.g. PRODUCE before 2015-06."""
    S, T = y.shape
    z = np.nan_to_num(y)
    n = (~np.isnan(y)).astype(np.float64)
    C = np.concatenate([np.zeros((S, 1)), np.cumsum(z, 1)], 1)
    N = np.concatenate([np.zeros((S, 1)), np.cumsum(n, 1)], 1)
    m = (C[:, win:] - C[:, :-win]) / np.maximum(N[:, win:] - N[:, :-win], 1)     # trailing mean ending at day j+win-1
    cnt = N[:, win:] - N[:, :-win]
    rm = (C[:, -1] - C[:, -ref - 1]) / np.maximum(N[:, -1] - N[:, -ref - 1], 1)
    bad = (m < rm[:, None] - brk) & (cnt >= win // 2)          # one-sided: low regimes only (keep spikes)
    bad[:, -ref:] = False
    for r in np.where(bad.any(1))[0]:
        j = np.where(bad[r])[0][-1] + win - 1
        y[r, :j + 1] = np.nan
    return y


def wsolve(A, b):
    """Batched SPD solve A (S,K,K) x = b (S,K)."""
    return np.linalg.solve(A, b[..., None])[..., 0]


# ----------------------------------------------------------------------------- ETS
ETS_GRID = [(a, g, phi) for a in (0.03, 0.08, 0.15, 0.3) for g in (0.02, 0.08) for phi in (0.0, 0.9)]


def ets_forecast(a, ok, dows, dows_f, sd, gid, sel="family", ets_beta=0.02, clip=3.0, crit_days=182,
                 hs=(1, 7, 14)):
    """Additive damped-trend Holt-Winters with weekly seasonality, vectorised over series x parameter grid.
    a (S,T) adjusted series (regressor effects removed), ok mask, dows (T,) / dows_f (H,) day-of-week,
    sd (S,) residual sd for error clipping. Parameters chosen on in-sample h-step errors (h in hs),
    per series or per prior group (sum of variance-normalised errors). Returns (S,H) forecasts."""
    S, T = a.shape
    al = np.array([g[0] for g in ETS_GRID])[None, :]
    ga = np.array([g[1] for g in ETS_GRID])[None, :]
    ph = np.array([g[2] for g in ETS_GRID])[None, :]
    be = np.where(ph > 0, ets_beta, 0.0)
    G = al.shape[1]
    # init from each series' first 56 valid days: level = mean, seasonal = dow means - mean
    first = ok & (np.cumsum(ok, 1) <= 56)
    a0 = np.where(first, a, np.nan)
    with np.errstate(all="ignore"):
        l0 = np.nan_to_num(np.nanmean(a0, 1))
        s0 = np.zeros((S, 7))
        for k in range(7):
            m = dows == k
            s0[:, k] = np.nan_to_num(np.nanmean(a0[:, m], 1) - l0)
    l = np.repeat(l0[:, None], G, 1)
    b = np.zeros((S, G))
    sea = np.repeat(s0[:, None, :], G, 1)                       # (S,G,7)
    R = max(hs) + 1
    ring_l = np.zeros((R, S, G))
    ring_b = np.zeros((R, S, G))
    ring_s = np.zeros((R, S, G, 7))
    phisum = {h: (ph[0] ** np.arange(1, h + 1)[:, None]).sum(0)[None, :] for h in hs}
    crit = np.zeros((S, G))
    cnt = np.zeros(S)
    lim = clip * sd[:, None]
    for t in range(T):
        d = dows[t]
        v = ok[:, t]
        if t >= T - crit_days and t >= 56 + max(hs):
            for h in hs:
                j = (t - h) % R
                f = ring_l[j] + phisum[h] * ring_b[j] + ring_s[j][:, :, d]
                e = np.clip(a[:, t:t + 1] - f, -lim, lim)
                crit += np.where(v[:, None], e ** 2, 0.0)
            cnt += v
        f1 = l + ph * b + sea[:, :, d]
        e = np.clip(a[:, t:t + 1] - f1, -lim, lim)
        e = np.where(v[:, None], e, 0.0)
        l = l + ph * b + al * e
        b = ph * b + be * e
        sea[:, :, d] = sea[:, :, d] + ga * e
        j = t % R
        ring_l[j], ring_b[j], ring_s[j] = l, b, sea
    crit = crit / np.maximum(cnt, 1)[:, None] / np.maximum(sd, 1e-3)[:, None] ** 2
    if sel == "family":
        gm = np.zeros((gid.max() + 1, G))
        np.add.at(gm, gid, crit)
        best = gm.argmin(1)[gid]
    else:
        best = crit.argmin(1)
    r = np.arange(S)
    lb, bb, sb, pb = l[r, best], b[r, best], sea[r, best], ph[0, best]
    hh = np.arange(1, H + 1)
    cum = np.cumsum(pb[:, None] ** hh[None, :], 1)
    return lb[:, None] + cum * bb[:, None] + sb[:, dows_f], best


# ----------------------------------------------------------------------------- model
def fit_predict(dd, P, fc, span=730, hl=240.0, nfour=1, ridge0=1.0, eb_mult=3.0, trend_lam=50.0,
                prior="family", lvl=1.0, lvl_hl=3.0, lvl_damp=0.85, tau_floor=1e-4, iters=1, level="spline", kn=28,
                rw=100.0, ly=True, zrun=28, huber=0.0, slope=0.0, fz=True, brk=2.0, ets=0.0, ets_span=365,
                ets_sel="family", store_prior=0.7, verbose=True):
    Y = dd["Y"]
    keys = dd["keys"]
    t0 = max(fc - span + 1, 0)
    X, names, grp = design(dd, P, t0, fc + H, fc, nfour=nfour, level=level, kn=kn, ly=ly)
    K = X.shape[-1]
    T = fc - t0 + 1
    Xf, Xp = X[:, :T], X[:, T:]
    y = mask_zero_runs(Y, t0, fc, zrun)
    if fz:
        y = mask_family_zero_days(y, keys.family.values)
    if brk:
        y = mask_breaks(y, brk)
    ok = ~np.isnan(y)
    age = fc - np.arange(t0, fc + 1)
    w = np.where(ok, 0.5 ** (age / hl)[None, :], 0.0)
    y = np.nan_to_num(y)
    XW = Xf * w[..., None]
    A = np.matmul(XW.transpose(0, 2, 1), Xf)                     # (S,K,K)
    b = np.matmul(XW.transpose(0, 2, 1), y[..., None])[..., 0]
    sw = w.sum(1)
    free = np.isin(grp, ["icpt", "level"])                       # not shrunk toward the prior
    lvc = np.where(grp == "level")[0]
    R = np.zeros((K, K))                                         # random-walk penalty on level knots
    if len(lvc) > 1:
        D = np.zeros((len(lvc) - 1, K))
        D[np.arange(len(lvc) - 1), lvc[:-1]] = 1
        D[np.arange(len(lvc) - 1), lvc[1:]] = -1
        R = D.T @ D
    # stage 1: light ridge toward 0 on shape coefficients
    pen0 = np.full(K, ridge0)
    pen0[free] = 1e-6
    pen0[grp == "trend"] = trend_lam
    s2 = np.full(len(y), 0.05)
    w_base = w
    for k in range(4 if huber else 2):                           # s2-scaled random-walk penalty (+ Huber IRLS)
        A1 = A + np.eye(K)[None] * pen0[None, :, None] + (s2 * rw)[:, None, None] * R[None]
        beta = wsolve(A1, b)
        res = y - np.matmul(Xf, beta[..., None])[..., 0]
        s2 = np.maximum((w * res ** 2).sum(1) / np.maximum(sw, 1e-9), 1e-3)
        if huber and k < 3:
            u = np.abs(res) / (huber * np.sqrt(s2)[:, None])
            w = w_base * np.where(u > 1, 1 / np.maximum(u, 1e-9), 1.0)
            XW = Xf * w[..., None]
            A = np.matmul(XW.transpose(0, 2, 1), Xf)
            b = np.matmul(XW.transpose(0, 2, 1), y[..., None])[..., 0]
            sw = w.sum(1)
    # prior groups
    if prior == "family":
        gid = pd.factorize(keys.family)[0]
    elif prior == "typefam":
        stype = dd["stores"].set_index("store_nbr").type.reindex(keys.store_nbr).values
        gid = pd.factorize(pd.Series(stype).astype(str) + "|" + keys.family.values)[0]
    else:
        raise ValueError(prior)
    G = gid.max() + 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        level_ = np.nanmean(np.where(ok, Y[:, t0:fc + 1], np.nan)[:, -56:], axis=1)
    vol = np.clip(np.nan_to_num(level_), 0, None) * (sw > 1)     # volume weight for prior mean
    for it in range(iters):
        Ainv = np.linalg.inv(A1)
        V = s2[:, None] * np.diagonal(Ainv, axis1=1, axis2=2)    # (S,K) sampling variance
        b0 = np.zeros((G, K))
        tau2 = np.zeros((G, K))
        for g in range(G):
            r = gid == g
            wv = vol[r]
            if wv.sum() <= 0:
                wv = np.ones(r.sum())
            wv = wv / wv.sum()
            b0[g] = (wv[:, None] * beta[r]).sum(0)
        b0[:, grp == "trend"] = 0.0
        prm = b0[gid]                                            # (S,K)
        if store_prior:
            # additive two-way prior for store-level phenomena: family mean + store deviation (dow, holidays, payday)
            sg = np.isin(grp, ["dow", "hol", "pay"])
            st = keys.store_nbr.values - 1
            dev = (beta - prm)[:, sg] * vol[:, None]
            num = np.zeros((st.max() + 1, sg.sum()))
            den = np.zeros(st.max() + 1)
            np.add.at(num, st, dev)
            np.add.at(den, st, vol)
            prm[:, sg] += store_prior * num[st] / np.maximum(den[st], 1e-9)[:, None]
        for g in range(G):
            r = gid == g
            wv = vol[r]
            if wv.sum() <= 0:
                wv = np.ones(r.sum())
            wv = wv / wv.sum()
            v = (wv[:, None] * (beta[r] - prm[r]) ** 2).sum(0) - (wv[:, None] * V[r]).sum(0)
            tau2[g] = np.maximum(v, tau_floor)
        lam = s2[:, None] / tau2[gid] / eb_mult                  # (S,K)
        lam[:, free] = 1e-6
        prm[:, free] = 0.0
        lam[:, grp == "trend"] = np.maximum(lam[:, grp == "trend"], trend_lam)
        A1 = A + lam[:, :, None] * np.eye(K)[None] + (s2 * rw)[:, None, None] * R[None]
        beta = wsolve(A1, b + lam * prm)
        res = y - np.matmul(Xf, beta[..., None])[..., 0]
        s2 = np.maximum((w * res ** 2).sum(1) / np.maximum(sw, 1e-9), 1e-3)
        if verbose:
            print(f"  EB iter {it}: median lam per group",
                  {str(g): round(float(np.median(lam[:, grp == g])), 1) for g in np.unique(grp) if g not in ("icpt", "level")},
                  flush=True)
    pred = np.matmul(Xp, beta[..., None])[..., 0]
    if ets:
        # ETS on the series with the known-regressor effects (Fourier, payday, xmas, holidays, promo, ly) removed
        ex = np.isin(grp, ["four", "pay", "xmas", "hol", "promo", "ly"])
        eff_f = np.matmul(Xf[:, :, ex], beta[:, ex, None])[..., 0]
        eff_p = np.matmul(Xp[:, :, ex], beta[:, ex, None])[..., 0]
        ts = min(ets_span, T)
        dw = DATES[np.arange(t0, fc + H + 1)].day_of_week.values
        fe, best = ets_forecast((y - eff_f)[:, -ts:], ok[:, -ts:], dw[T - ts:T], dw[T:], np.sqrt(s2), gid, sel=ets_sel)
        if verbose:
            print("  ETS grid choice counts", np.bincount(best, minlength=len(ETS_GRID)), flush=True)
        pred = (1 - ets) * pred + ets * (fe + eff_p)
    if slope and (grp == "level").sum() > 1:
        # damped local trend: last spline segment slope, extrapolated with damping phi (ETS(A,Ad,N)-like)
        lvc = np.where(grp == "level")[0]
        sl = (beta[:, lvc[0]] - beta[:, lvc[1]]) / kn
        cum = np.cumsum(slope ** np.arange(1, H + 1))
        pred = pred + sl[:, None] * cum[None, :]
    if lvl:
        # local level (ETS(A,N,N)-like): exponentially weighted mean of recent residuals, half-life lvl_hl
        ww = np.where(ok, 0.5 ** (age / lvl_hl)[None, :], 0.0)[:, -8 * int(lvl_hl) - 7:]
        rr = res[:, -ww.shape[1]:]
        corr = (rr * ww).sum(1) / np.maximum(ww.sum(1), 1e-9)
        pred = pred + lvl * corr[:, None] * (lvl_damp ** np.arange(1, H + 1))[None, :]
    return np.clip(pred, 0, 18).astype(np.float32), beta, names


def run(window, name="m21", p16="sel", **kw):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    M, beta, names = fit_predict(dd, P, fc, **kw)
    first = np.where((np.nan_to_num(dd["Y"][:, :fc + 1]) > 0).any(1), 1, 0)
    M[first == 0] = 0
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(out / f"{window}.npy", Mz)
    if window != "test":
        truth = dd["Y"][:, fc + 1:fc + 17]
        okm = ~np.isnan(truth)
        if window in EXCLUDE:
            okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
        sc = float(np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        return sc
    print(f"[{window}] {name} done ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- blend evaluation
def blend_eval(name, base=("m1_v2", "h_500k_bs"), wins=("A", "B", "T1", "T2")):
    dd = load()
    rows = []
    for w in wins:
        fc = di(WINDOWS[w])
        truth = dd["Y"][:, fc + 1:fc + 17]
        okm = ~np.isnan(truth)
        if w in EXCLUDE:
            okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[w]).values[:, None]
        b = np.mean([np.load(ROOT / "preds" / m / f"{w}.npy") for m in base], axis=0)
        n = np.load(ROOT / "preds" / name / f"{w}.npy")
        rows.append((w, b[okm].astype(np.float64), n[okm].astype(np.float64), truth[okm].astype(np.float64)))

    def rm(x, t):
        return float(np.sqrt(np.mean((x - t) ** 2)))

    grid = np.round(np.arange(0, 0.61, 0.01), 2)
    pooled = [np.mean([rm((1 - a) * b + a * n, t) for _, b, n, t in rows]) for a in grid]
    a = float(grid[int(np.argmin(pooled))])
    print(f"blend eval {name} vs 0.5*{base[0]} + 0.5*{base[1]}; pooled weight a={a:.2f}")
    print(f"{'win':4s} {'m21':>8s} {'base':>8s} {'blend':>8s} {'gain':>8s} {'d':>7s} {'a_win':>6s}")
    for w, b, n, t in rows:
        aw = float(grid[int(np.argmin([rm((1 - x) * b + x * n, t) for x in grid]))])
        print(f"{w:4s} {rm(n, t):8.5f} {rm(b, t):8.5f} {rm((1 - a) * b + a * n, t):8.5f} "
              f"{rm((1 - a) * b + a * n, t) - rm(b, t):+8.5f} {rm(n, b):7.4f} {aw:6.2f}")
    print(f"pooled(mean of 4) base {pooled[0]:.5f} blend {min(pooled):.5f} gain {min(pooled) - pooled[0]:+.5f}")
    return a, min(pooled) - pooled[0]


if __name__ == "__main__":
    import inspect
    ap = argparse.ArgumentParser()
    ap.add_argument("window", help="A|B|T1|T2|test, comma list, 'all' (A,B,T1,T2) or 'blend'")
    ap.add_argument("--name", default="m21")
    ap.add_argument("--p16", default="sel")
    defaults = {k: v.default for k, v in inspect.signature(fit_predict).parameters.items()
                if v.default is not inspect.Parameter.empty and k != "verbose"}
    for k, v in defaults.items():           # every fit_predict option is a CLI flag; defaults = final config
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", action=argparse.BooleanOptionalAction, default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    if a.window == "blend":
        blend_eval(a.name)
        sys.exit()
    kw = {k: getattr(a, k) for k in defaults}
    for w in (["A", "B", "T1", "T2"] if a.window == "all" else a.window.split(",")):
        run(w, a.name, a.p16, **kw)
