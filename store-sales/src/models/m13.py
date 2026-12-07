"""M13 - deep learning model: learned panel decomposition ("factor" network).

log1p sales[t, store, family] =
    local level (piecewise-linear knots every `spacing` days, flat beyond the last knot)
  + weekly profile per store x family + per store
  + store-traffic factors (small MLP of store / calendar / promotions) x learned family loadings
  + national family-calendar MLP
  + promotion elasticities (per series linear slopes + shared promotion MLP)
Fitted by SGD on the last `span` days with recency weights and smoothness / shrinkage penalties.

Our own implementation of the "panel factor" idea in the public notebook
rouaanaim/store-sales-neural-demand-forecasts.

Usage: .venv/bin/python -I src/models/m13.py <window> [--seeds 0,1,...] [--steps 2800] [--span 760]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from panel import DATES, di, load, p16fix  # noqa: E402

WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15",
           "test": "2017-08-15"}
EXCLUDE = {"B": [18, 25]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NS, NF, H = 54, 33, 16


def zero_rule(pred, Y, c, days=21):
    dead = np.nansum(np.nan_to_num(Y[:, c - days + 1:c + 1]), axis=1) == 0
    pred = pred.copy()
    pred[dead] = 0
    return pred, dead


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def prepare(dd, P, cut, span, spacing):
    start = max(0, cut - span)
    end = cut + H
    Y = dd["Y"][:, start:cut].T.reshape(-1, NS, NF)
    opened = np.nansum(np.expm1(np.nan_to_num(Y)), 2, keepdims=True) > 0
    keep = np.isfinite(Y) & opened
    logs = np.where(keep, np.nan_to_num(Y), 0).astype(np.float32)
    st = dd["stores"].set_index("store_nbr").loc[np.arange(1, NS + 1)]
    kind = pd.Categorical(st["type"]).codes.astype(np.int64)
    state = pd.Categorical(st["state"]).codes.astype(np.int64)
    cluster = pd.Categorical(st["cluster"]).codes.astype(np.int64)
    dates = DATES[start:end]
    th = 2 * np.pi * dates.day_of_year.values / 365.25
    day = dates.day.values
    ml = dates.days_in_month.values
    semi = np.where(day < 16, (day - 1) / 15, (day - 16) / (ml - 15))
    cal = [np.eye(7)[dates.day_of_week.values], (day / 31.0)[:, None],
           ((day == 15) | dates.is_month_end)[:, None], np.isin(day, (1, 2, 16))[:, None]]
    cal += [f(k * th)[:, None] for k in (1, 3, 4, 6, 9, 12) for f in (np.cos, np.sin)]
    cal += [f(k * 2 * np.pi * semi)[:, None] for k in (1, 2, 3) for f in (np.cos, np.sin)]
    cal = np.concatenate(cal, 1).astype(np.float32)                       # T' x C
    hol = dd["HOL"][:, start:end].astype(np.float32).transpose(1, 0, 2)   # T' x S x 7
    common = np.concatenate([np.broadcast_to(cal[:, None], (len(dates), NS, cal.shape[1])), hol], 2)
    promo = np.log1p(P[:, start:end].T.reshape(-1, NS, NF)).astype(np.float32)
    same = np.empty_like(promo)
    for g in np.unique(kind):
        same[:, kind == g] = promo[:, kind == g].mean(1, keepdims=True)
    feats = [promo, np.broadcast_to(promo.mean(1, keepdims=True), promo.shape), same,
             np.broadcast_to(promo.mean(2, keepdims=True), promo.shape)]
    for age in (7, 28):
        c = np.concatenate([np.repeat(promo[:1], age, 0), promo]).cumsum(0, dtype=np.float64)
        feats.append(((c[age:] - c[:-age]) / age).astype(np.float32))
    pf = np.stack(feats, -1)                                               # T' x S x F x 6
    n = len(logs)
    last = n - 1 - spacing // 2
    knots = np.arange(last, -1, -spacing)[::-1].copy()
    pos = np.interp(np.arange(len(dates)), knots, np.arange(len(knots))).astype(np.float32)
    init = np.stack([logs[max(0, k - spacing):k + spacing + 1].sum(0) /
                     np.maximum(keep[max(0, k - spacing):k + spacing + 1].sum(0), 1) for k in knots]).astype(np.float32)
    t, s = np.where(keep.any(2))
    age = n - 1 - t
    w = 0.15 + 0.85 * np.exp2(-age / 110.0)
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a)).to(DEV)  # noqa: E731
    data = dict(promo=T(pf), common=T(common), dow=T(dates.day_of_week.values.astype(np.int64)), pos=T(pos),
                kind=T(kind), state=T(state), cluster=T(cluster), logs=T(logs), valid=T(keep.astype(np.float32)),
                init=T(init))
    return data, t, s, w / w.sum(), n


class FactorNet(nn.Module):
    def __init__(self, d, nfac=5):
        super().__init__()
        self.d = d
        nk = d["init"].shape[0]
        self.nk = nk
        self.level = nn.Parameter(d["init"].clone())
        self.register_buffer("level0", d["init"].clone())
        self.week = nn.Parameter(torch.zeros(NS, 7, NF))
        self.week_store = nn.Parameter(torch.zeros(NS, 7))
        self.store = nn.Embedding(NS, 12)
        self.kind = nn.Embedding(int(d["kind"].max()) + 1, 5)
        self.cluster = nn.Embedding(int(d["cluster"].max()) + 1, 6)
        self.state = nn.Embedding(int(d["state"].max()) + 1, 6)
        self.wd = nn.Embedding(7, 5)
        nc = d["common"].shape[-1]
        self.loading = nn.Parameter(torch.zeros(NS, NF, nfac))
        self.fam_loading = nn.Parameter(torch.zeros(NF, nfac))
        self.store_net = mlp(12 + 5 + 6 + 6 + 5 + nc + 2 * NF, 72, nfac)
        self.fam_net = mlp(5 + 6 + 6 + 5 + nc + NF, 80, NF)
        self.fam = nn.Embedding(NF, 10)
        self.promo_net = mlp(6 + 10 + 5 + 1 + 2, 40, 1)
        self.slopes = nn.Parameter(torch.zeros(NS, NF, 3))
        self.fam_slopes = nn.Parameter(torch.zeros(NF, 3))
        self.register_buffer("fid", torch.arange(NF))

    def specific(self):
        return [self.level, self.week, self.week_store, self.loading, self.slopes, self.fam_loading, self.fam_slopes]

    def forward(self, t, s):
        d = self.d
        pos = d["pos"][t]
        i = pos.long()
        fr = (pos - i)[:, None]
        lv = (1 - fr) * self.level[i, s] + fr * self.level[(i + 1).clamp(max=self.nk - 1), s]
        p = d["promo"][t, s]                                   # B x F x 6
        cal = d["common"][t, s]
        dow = d["dow"][t]
        loc = torch.cat([self.kind(d["kind"][s]), self.state(d["state"][s]), self.cluster(d["cluster"][s]),
                         self.wd(dow), cal], -1)
        traffic = self.store_net(torch.cat([self.store(s), loc, p[:, :, 0], p[:, :, 0] - p[:, :, 2]], -1))
        load = self.loading[s] + self.fam_loading
        tr = traffic[:, 0, None] + (traffic[:, None, :] * load).sum(-1)
        fam_term = self.fam_net(torch.cat([loc, p[:, :, 1]], -1))
        raw = p[:, :, 0]
        sl = self.slopes[s] + self.fam_slopes
        lin = (sl * torch.stack([raw, (raw > 0).float(), raw - p[:, :, 2]], -1)).sum(-1)
        B = len(t)
        pin = torch.cat([p, self.fam(self.fid).expand(B, -1, -1), self.wd(dow)[:, None].expand(-1, NF, -1),
                         lv[:, :, None], (raw - p[:, :, 4])[:, :, None], (raw - p[:, :, 5])[:, :, None]], -1)
        loc_p = self.promo_net(pin).squeeze(-1)
        return lv + self.week[s, dow] + self.week_store[s, dow, None] + tr + fam_term + lin + loc_p

    def penalty(self, k):
        dl = self.level[1:] - self.level[:-1]
        smooth = (dl ** 2 + 0.0025).sqrt().mean()
        return k * (0.047 * smooth + 0.009 * ((self.level - self.level0) ** 2).mean()
                    + 0.08 * (self.week ** 2).mean() + 0.075 * (self.slopes ** 2).mean()
                    + 0.06 * (self.loading ** 2).mean())


def run(window, seeds=(0,), steps=2800, span=760, spacing=27, bs=128, pen=1.0, name="m13", p16="sel"):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    cut = fc + 1
    t0 = time.time()
    data, t, s, w, n = prepare(dd, P, cut, span, spacing)
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    tt = torch.as_tensor(np.repeat(np.arange(n, n + H), NS)).to(DEV)
    ss = torch.as_tensor(np.tile(np.arange(NS), H)).to(DEV)
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        torch.manual_seed(sd)
        rng = np.random.default_rng(sd)
        net = FactorNet(data).to(DEV)
        spec = net.specific()
        ids = set(map(id, spec))
        opt = torch.optim.AdamW([{"params": spec, "lr": 0.024, "weight_decay": 2e-4},
                                 {"params": [q for q in net.parameters() if id(q) not in ids], "lr": 1.8e-3,
                                  "weight_decay": 7e-3}])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
        idx = torch.as_tensor(rng.choice(len(t), size=(steps, bs), p=w)).to(DEV)
        tg, sg = torch.as_tensor(t).to(DEV), torch.as_tensor(s).to(DEV)
        for k in range(steps):
            td, sd_ = tg[idx[k]], sg[idx[k]]
            out = net(td, sd_)
            v = data["valid"][td, sd_]
            loss = (((out - data["logs"][td, sd_]) ** 2) * v).sum() / v.sum() + net.penalty(pen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            out = net(tt, ss).clamp(0, 18).cpu().numpy()      # (16*54, 33)
        M = np.zeros((NS * NF, H), np.float32)
        hh = np.repeat(np.arange(H), NS)
        st = np.tile(np.arange(NS), H)
        for j in range(NF):
            M[st * NF + j, hh] = out[:, j]
        acc += M
        msg = ""
        if window != "test":
            Mz, _ = zero_rule(acc / (i + 1), dd["Y"], fc)
            msg = f" ens{i + 1} {np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)):.5f}"
        print(f"  [{window}] {name} seed {sd} {time.time() - t0:.0f}s{msg}", flush=True)
    M = (acc / len(seeds)).astype(np.float32)
    first = (np.nan_to_num(dd["Y"][:, :fc + 1]) > 0).any(1)
    M[~first] = 0
    o = ROOT / "preds" / name
    o.mkdir(parents=True, exist_ok=True)
    np.save(o / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(o / f"{window}.npy", Mz)
    if window != "test":
        sc = float(np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--span", type=int, default=760)
    ap.add_argument("--spacing", type=int, default=27)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--pen", type=float, default=1.0)
    ap.add_argument("--name", default="m13")
    a = ap.parse_args()
    run(a.window, tuple(int(x) for x in a.seeds.split(",")), a.steps, a.span, a.spacing, a.bs, a.pen, a.name)
