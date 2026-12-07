"""M11 - deep learning model: store-level statistical-feature networks (plain and hurdle heads).

Our own implementation of the modelling ideas in the public notebook
rouaanaim/store-sales-neural-demand-forecasts (StoreNet / HurdleNet): each sample is
(store, origin, target day) with all 33 families; features are prefix-sum statistics of log sales
that end before the origin (daily / same-weekday means, promotion lift, last-year windows,
national family and store-type peer levels) plus the known promotion schedule and calendar.
Trained on GPU with a small sample budget (strong implicit regularisation), many seeds averaged.

Usage: .venv/bin/python -I src/models/m11.py <window> [--head plain|hurdle] [--seeds 0,1,2] ...
Writes preds/<name>/<window>.npy (1782 x 16 log1p; zero rule applied).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from panel import DATES, di, load, p16fix  # noqa: E402

WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15",
           "test": "2017-08-15"}
EXCLUDE = {"B": [18, 25]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NS, NF, H = 54, 33, 16
STAPLE = ["BEVERAGES", "GROCERY I", "PRODUCE", "DAIRY", "CLEANING", "BREAD/BAKERY", "PERSONAL CARE", "MEATS"]


def zero_rule(pred, Y, c, days=21):
    dead = np.nansum(np.nan_to_num(Y[:, c - days + 1:c + 1]), axis=1) == 0
    pred = pred.copy()
    pred[dead] = 0
    return pred, dead


def prefix(x, stride=1):
    """p[e] = sum of x[e-stride], x[e-2*stride], ... (all earlier days with the same residue)."""
    p = np.zeros((len(x) + stride, *x.shape[1:]), np.float32)
    for off in range(stride):
        np.cumsum(x[off::stride], axis=0, dtype=np.float32, out=p[off + stride::stride])
    return p


class History:
    """Statistics of sales strictly before `cut` (= first forecast day); schedule known to cut+16."""

    def __init__(self, d, P, cut, hurdle=False, extra=False):
        self.extra = extra
        T = cut
        self.cut = cut
        Y = d["Y"][:, :T].T.reshape(T, NS, NF)                  # day x store x family
        opened = np.nansum(np.expm1(np.nan_to_num(Y)), -1) > 0
        self.valid = np.isfinite(Y) & opened[:, :, None]
        self.opened = opened
        self.log = np.where(self.valid, np.nan_to_num(Y), 0).astype(np.float32)
        self.sched = np.log1p(P[:, :cut + H].T.reshape(cut + H, NS, NF)).astype(np.float32)
        self.sched_fam = self.sched.mean(1)                      # day x family (national)
        self.tot = {k: prefix(self.log, k) for k in (1, 7)}
        self.cnt = {k: prefix(self.valid.astype(np.float32), k) for k in (1, 7)}
        self.sq = prefix(self.log ** 2)
        pday = (self.sched[:cut] > 0) & self.valid
        self.promo_tot = prefix(self.sched[:cut] * self.valid)
        self.promo_sales = prefix(self.log * pday)
        self.promo_cnt = prefix(pday.astype(np.float32))
        fam_mean = self.log.sum(1) / np.maximum(1, self.valid.sum(1))
        self.fam_tot = prefix(fam_mean)
        self.fam_wk = prefix(fam_mean, 7)
        st = d["stores"].set_index("store_nbr").loc[np.arange(1, NS + 1)]
        self.kind = pd.Categorical(st["type"]).codes.astype(np.int64)
        self.cluster = st["cluster"].values.astype(np.int64) - 1
        pd_, pw = [], []
        for k in range(self.kind.max() + 1):
            m = self.kind == k
            ml = self.log[:, m].sum(1) / np.maximum(1, self.valid[:, m].sum(1))
            pd_.append(prefix(ml))
            pw.append(prefix(ml, 7))
        self.peer_d, self.peer_w = np.stack(pd_), np.stack(pw)
        self.hurdle = hurdle
        if hurdle:
            pos = (self.log > 0).astype(np.float32)
            self.pos = {k: prefix(pos, k) for k in (1, 7)}
            self.sched_roll = prefix(self.sched)
        fam_names = sorted(d["keys"].family.unique())
        self.staple = np.array([fam_names.index(f) for f in STAPLE])
        # calendar (global) + holidays (per store)
        dow = DATES.day_of_week.values
        cal = [np.eye(7)[dow], (DATES.day.values / 31.0)[:, None],
               ((DATES.day.values == 15) | DATES.is_month_end)[:, None],
               np.isin(DATES.day.values, (1, 2, 16))[:, None],
               np.sin(2 * np.pi * DATES.day_of_year.values / 365.25)[:, None],
               np.cos(2 * np.pi * DATES.day_of_year.values / 365.25)[:, None]]
        self.cal = np.concatenate(cal, 1).astype(np.float32)
        hol = d["HOL"].astype(np.float32)                        # store x day x 7
        hany = hol.max(2)
        self.hol = np.concatenate([hol, np.roll(hany, 1, 1)[..., None], np.roll(hany, -1, 1)[..., None]], 2)
        self.dow, self.month = dow, DATES.month.values - 1

    def features(self, o, t, s):
        """o: origin (first unknown day), t: target day, s: store. Returns x (n,33,F), ctx (n,C), ids (n,4)."""
        we = o + (t - o) % 7                                     # one week past last same-weekday < o

        def diff(p, e, back):
            return p[e, s] - p[np.maximum(e - back, 0), s]

        def mean(e, n, k=1):
            left = np.maximum(e - k * n, e % k)
            return (self.tot[k][e, s] - self.tot[k][left, s]) / np.maximum(1, self.cnt[k][e, s] - self.cnt[k][left, s])

        daily = {n: mean(o, n) for n in (3, 7, 14, 28, 56, 91, 182, 365)}
        weekly = {n: mean(we, n, 7) for n in (2, 4, 8, 13, 26)}
        mu = daily[28]
        p = self.sched[t, s]
        fp = self.sched_fam[t]
        prior = diff(self.promo_tot, o, 28) / np.maximum(1, diff(self.cnt[1], o, 28))
        v = [mu, *[daily[k] - mu for k in (3, 7, 14, 56, 91, 182, 365)],
             *[weekly[k] - mu for k in (2, 4, 8, 13, 26)], p, p - fp, fp, p - prior, prior]
        for k in (1, 2, 3, 4):
            lag = we - 7 * k
            v += [np.where(self.valid[lag, s], self.log[lag, s] - mu, 0), self.sched[lag, s] - p]
        for n in (28, 91):
            c = diff(self.cnt[1], o, n)
            pn = diff(self.promo_cnt, o, n)
            v += [np.sqrt(np.maximum(0, diff(self.sq, o, n) / np.maximum(c, 1) - daily[n] ** 2)),
                  (diff(self.promo_sales, o, n) + 3 * daily[n]) / (pn + 3) - mu, pn / np.maximum(c, 1)]
        for back in (364, 728):
            e = np.maximum(0, t - back + 8)
            v.append(mean(e, 15) - mu)
        g = (self.fam_tot[o] - self.fam_tot[o - 28]) / 28
        gw = (self.fam_wk[we] - self.fam_wk[we - 56]) / 8
        v += [g, gw - g, self.sched[np.maximum(0, t - 1), s] - p, self.sched[np.minimum(o + H - 1, t + 1), s] - p]
        kd = self.kind[s]
        pmu = (self.peer_d[kd, o] - self.peer_d[kd, o - 28]) / 28
        pwk = (self.peer_w[kd, we] - self.peer_w[kd, we - 56]) / 8
        v += [pmu, pwk - pmu]
        for age in (364, 728):
            for w in (7, 35):
                e = np.maximum(t - age + w // 2 + 1, 0)
                ply = (self.peer_d[kd, e] - self.peer_d[kd, np.maximum(e - w, 0)]) / w
                v.append(ply - pmu)
        for n in (7, 28):
            v.append(diff(self.cnt[1], o, n) / n)
        if self.extra:
            for back in (364, 728):
                tw = mean(np.maximum(t - back + 8, 0), 15)
                for w in (14, 28, 56):
                    v.append(tw - mean(np.maximum(o - back, 0), w))
                e = np.maximum(t - back + 8, 0)
                ob = np.maximum(o - back, 0)
                pt = (self.peer_d[kd, e] - self.peer_d[kd, np.maximum(e - 15, 0)]) / 15
                po = (self.peer_d[kd, ob] - self.peer_d[kd, np.maximum(ob - 28, 0)]) / 28
                v.append(pt - po)
            # same weekday last year (exact day and +-7) relative to last-year origin level
            ly0 = mean(np.maximum(o - 364, 0), 28)
            for off in (-371, -364, -357):
                ix = np.maximum(t + off, 0)
                v.append(np.where(self.valid[ix, s], self.log[ix, s] - ly0, 0))
        if self.hurdle:
            for e, n, k in ((o, 7, 1), (o, 28, 1), (o, 91, 1), (we, 8, 7)):
                c = self.pos[k][e, s] - self.pos[k][np.maximum(e - n * k, 0), s]
                tt = self.tot[k][e, s] - self.tot[k][np.maximum(e - n * k, 0), s]
                op = self.cnt[k][e, s] - self.cnt[k][np.maximum(e - n * k, 0), s]
                v += [c / np.maximum(op, 1), tt / np.maximum(c, 1)]
            for off in (-7, -3, 3, 7):
                ix = np.clip(t + off, 0, o + H - 1)
                v.append(self.sched[ix, s] - p)
            for w in (4, 14, 28):
                e = np.minimum(t + 1 + w // 2, o + H)
                v.append((self.sched_roll[e, s] - self.sched_roll[np.maximum(e - w, 0), s]) / w - p)
            same = self.sched[we[:, None] - 7 * np.arange(1, 5), s[:, None]]
            v += [same.mean(1) - p, same.std(1)]
        x = np.stack(v, -1).astype(np.float32)
        ctx = np.concatenate([self.cal[t], self.hol[s, t], ((t - o + 1) / H)[:, None]], 1).astype(np.float32)
        ids = np.stack([s, self.dow[t], self.month[t], self.kind[s]], 1)
        return x, ctx, ids

    def build(self, o, t, s, chunk=4096):
        out = [self.features(o[i:i + chunk], t[i:i + chunk], s[i:i + chunk]) for i in range(0, len(o), chunk)]
        return [np.concatenate(z) for z in zip(*out)]

    def training(self, rng, n, span=1000, recent=290, recent_frac=0.48, lo_min=800):
        lo = max(lo_min, self.cut - span)
        t = rng.integers(lo, self.cut, n)
        r = rng.random(n) < recent_frac
        t[r] = rng.integers(max(lo, self.cut - recent), self.cut, r.sum())
        o = t - rng.integers(H, size=n)
        s = rng.integers(NS, size=n)
        keep = self.opened[t, s]
        o, t, s = o[keep], t[keep], s[keep]
        x, ctx, ids = self.build(o, t, s)
        return x, ctx, ids, self.log[t, s], self.valid[t, s].astype(np.float32)

    def test(self):
        t = np.repeat(np.arange(self.cut, self.cut + H), NS)
        s = np.tile(np.arange(NS), H)
        return self.build(np.full_like(t, self.cut), t, s), t, s


class Net(nn.Module):
    def __init__(self, nfeat, nctx, nkind, staple, hurdle=False, d=48, drop=0.05):
        super().__init__()
        self.hurdle = hurdle
        self.register_buffer("fid", torch.arange(NF))
        self.register_buffer("staple", torch.from_numpy(staple))
        self.fam = nn.Embedding(NF, 12)
        self.series = nn.Embedding(NS * NF, 6)
        self.store = nn.Embedding(NS, 12)
        self.wd = nn.Embedding(7, 6)
        self.mon = nn.Embedding(12, 4)
        self.kind = nn.Embedding(nkind, 4)
        nout = 2 if hurdle else 1
        self.local = nn.Sequential(nn.Linear(nfeat + 18, 72), nn.SiLU(), nn.Linear(72, d))
        self.sw = nn.Linear(NF * 4, 36)
        self.ctx = nn.Sequential(nn.Linear(nctx + 26 + 36, 72), nn.SiLU(), nn.Linear(72, d))
        self.hidden = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 80), nn.SiLU(), nn.Dropout(drop), nn.Linear(80, d))
        self.traffic = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.Linear(d + 1, d), nn.SiLU(), nn.Linear(d, nout))
        self.readout = nn.Parameter(torch.zeros(NF, nout, d))
        self.skip = nn.Linear(nfeat, nout)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[nout - 1, 0] = 1.0                  # start from the 28-day level
            if hurdle:
                self.skip.bias[0] = 2.0

    def forward(self, x, ctx, ids):
        B = x.shape[0]
        fe = self.fam(self.fid).expand(B, -1, -1)
        se = self.series(ids[:, 0, None] * NF + self.fid)
        loc = self.local(torch.cat([x, fe, se], -1))
        sw = self.sw(x[:, :, [0, 1, 10, 13]].flatten(1))
        c = self.ctx(torch.cat([ctx, self.store(ids[:, 0]), self.wd(ids[:, 1]), self.mon(ids[:, 2]),
                                self.kind(ids[:, 3]), sw], 1))
        traffic = self.traffic(c)
        h = loc + c[:, None]
        h = h + self.hidden(h)
        z = self.skip(x) + self.out(torch.cat([h, traffic[:, None].expand(-1, NF, 1)], -1)) \
            + torch.einsum("bfd,fkd->bfk", h, self.readout)
        if self.hurdle:
            return torch.sigmoid(z[..., 0]) * F.softplus(z[..., 1]), z[..., 0], F.softplus(z[..., 1]), traffic[:, 0]
        return z[..., 0], None, None, traffic[:, 0]


def run(window, head="plain", seeds=(0,), steps=4000, bs=80, n=90000, lr=1.8e-3, wd=5e-3, d=48, drop=0.05,
        recent_frac=0.48, span=1000, name=None, p16="sel", extra=False, lo_min=800):
    name = name or f"m11_{head}"
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    hurdle = head == "hurdle"
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=hurdle, extra=extra)
    (xt, ct, it), tt, st = hist.test()
    xt, ct, it = (torch.from_numpy(a).to(DEV) for a in (xt, ct, it))
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(1000 + sd)
        x, c, ids, y, v = hist.training(rng, n, span=span, recent_frac=recent_frac, lo_min=lo_min)
        x = torch.from_numpy(x.astype(np.float16)).to(DEV)   # half storage; batches cast to fp32
        c, ids, y, v = (torch.from_numpy(a).to(DEV) for a in (c, ids, y, v))
        torch.manual_seed(sd)
        net = Net(x.shape[-1], c.shape[-1], int(hist.kind.max()) + 1, hist.staple, hurdle, d, drop).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        for _ in range(steps):
            b = torch.randint(len(x), (bs,), device=DEV, generator=gen)
            xx, yy, vv = x[b].float(), y[b], v[b]
            pred, logit, pos, traffic = net(xx, c[b], ids[b])
            loss = (((pred - yy) ** 2) * vv).sum() / vv.sum()
            ty = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
            loss = loss + 0.12 * ((traffic - ty) ** 2).mean()
            if hurdle:
                inc = (yy > 0).float()
                loss = loss + 0.22 * (F.binary_cross_entropy_with_logits(logit, inc, reduction="none") * vv).sum() / vv.sum() \
                    + 0.14 * (((pos - yy) ** 2) * inc).sum() / inc.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            out = net(xt, ct, it)[0].clamp(0, 18).cpu().numpy()      # (16*54, 33)
        M = np.zeros((NS * NF, H), np.float32)
        hh = tt - (fc + 1)
        for j in range(NF):
            M[st * NF + j, hh] = out[:, j]
        acc += M
        msg = ""
        if window != "test":
            Mz, _ = zero_rule(acc / (i + 1), dd["Y"], fc)
            msg = f" ens{i + 1} {np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)):.5f}"
        print(f"  [{window}] {name} seed {sd} {time.time() - t0:.0f}s{msg}", flush=True)
    M = (acc / len(seeds)).astype(np.float32)
    # series never sold before the cutoff -> 0
    first = np.where((np.nan_to_num(dd["Y"][:, :fc + 1]) > 0).any(1), 1, 0)
    M[first == 0] = 0
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(out / f"{window}.npy", Mz)
    if window != "test":
        sc = float(np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f}", flush=True)
        return sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--head", default="plain")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=80)
    ap.add_argument("--n", type=int, default=90000)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--wd", type=float, default=5e-3)
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--recent_frac", type=float, default=0.48)
    ap.add_argument("--span", type=int, default=1000)
    ap.add_argument("--name", default=None)
    ap.add_argument("--p16", default="sel")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--lo_min", type=int, default=800)
    a = ap.parse_args()
    run(a.window, a.head, tuple(int(s) for s in a.seeds.split(",")), a.steps, a.bs, a.n, a.lr, a.wd, a.d, a.drop,
        a.recent_frac, a.span, a.name, a.p16, a.extra, a.lo_min)
