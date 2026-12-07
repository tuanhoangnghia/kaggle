"""M17 - deep learning model: two-stage "structural + adaptive" network.

Stage 1: the M13 panel-factor network (local level knots + weekly profiles + store-traffic factors
+ calendar/holiday MLP + promotion elasticities) is fitted on all history before the cutoff.
Its non-level part E[t, store, family] (calendar, weekday, holiday and promotion effects) is
known for every day, including the 16 forecast days.

Stage 2: the M11 store-level network (hurdle head, big-sample settings) on statistics of the
de-seasonalised series r = log1p(sales) - E (levels, same-weekday means, lags, last-year windows,
peers), with the base forecast x0 = mean_28(r) + E[target] and E[target] / raw level as extra inputs.
Targets are raw log1p sales.

Idea from the "adaptive calendar" network of rouaanaim/store-sales-neural-demand-forecasts; our code.

Usage: .venv/bin/python -I src/models/m17.py <window> [--seeds 0,1] [--n 500000] [--steps 8000] [--s1seeds 4]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from m11 import EXCLUDE, NF, NS, WINDOWS, H, History, Net, prefix, zero_rule  # noqa: E402
from m13 import FactorNet, prepare  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def stage1(dd, P, cut, seeds=(0, 1, 2, 3), steps=2800, spacing=27, bs=128, global_e=False):
    """Return E (cut+H, NS, NF): factor-net output minus its local level, averaged over seeds."""
    data, t, s, w, n = prepare(dd, P, cut, cut, spacing)          # span = all history
    assert n == cut
    E = np.zeros((cut + H, NS, NF), np.float64)
    tt = torch.as_tensor(np.repeat(np.arange(cut + H), NS)).to(DEV)
    ss = torch.as_tensor(np.tile(np.arange(NS), cut + H)).to(DEV)
    for sd in seeds:
        torch.manual_seed(10_000 + sd)
        rng = np.random.default_rng(10_000 + sd)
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
            loss = (((out - data["logs"][td, sd_]) ** 2) * v).sum() / v.sum() + net.penalty(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            sch.step()
        net.eval()
        outs = []
        with torch.no_grad():
            for j in range(0, len(tt), 4096):
                td, sd_ = tt[j:j + 4096], ss[j:j + 4096]
                pos = data["pos"][td]
                i = pos.long()
                fr = (pos - i)[:, None]
                lv = (1 - fr) * net.level[i, sd_] + fr * net.level[(i + 1).clamp(max=net.nk - 1), sd_]
                e = net(td, sd_) - lv
                if global_e:                     # drop per-series weekday profile and promotion slopes
                    p = data["promo"][td, sd_]
                    raw = p[:, :, 0]
                    f = torch.stack([raw, (raw > 0).float(), raw - p[:, :, 2]], -1)
                    e = e - net.week[sd_, data["dow"][td]] - (net.slopes[sd_] * f).sum(-1)
                outs.append(e.cpu().numpy())
        E += np.concatenate(outs).reshape(cut + H, NS, NF)
    return (E / len(seeds)).astype(np.float32)


class ResidHistory(History):
    """M11 statistics on r = log - E; feature 0 becomes mean_28(r) + E[target]."""

    def __init__(self, d, P, cut, E, hurdle=True):
        super().__init__(d, P, cut, hurdle=hurdle)
        self.E = E
        raw = self.log
        self.raw_tot = prefix(raw)
        r = np.where(self.valid, raw - E[:cut], 0).astype(np.float32)
        self.raw_log = raw
        self.log = r
        self.tot = {k: prefix(r, k) for k in (1, 7)}
        self.sq = prefix(r ** 2)
        pday = (self.sched[:cut] > 0) & self.valid
        self.promo_sales = prefix(r * pday)
        fam_mean = r.sum(1) / np.maximum(1, self.valid.sum(1))
        self.fam_tot = prefix(fam_mean)
        self.fam_wk = prefix(fam_mean, 7)
        pd_, pw = [], []
        for k in range(self.kind.max() + 1):
            m = self.kind == k
            ml = r[:, m].sum(1) / np.maximum(1, self.valid[:, m].sum(1))
            pd_.append(prefix(ml))
            pw.append(prefix(ml, 7))
        self.peer_d, self.peer_w = np.stack(pd_), np.stack(pw)

    def features(self, o, t, s):
        x, ctx, ids = super().features(o, t, s)
        e = self.E[t, s]                                        # n x 33
        e_recent = self.E[o[:, None] - np.arange(1, 29)[None, :], s[:, None]].mean(1)
        c = np.maximum(1, self.cnt[1][o, s] - self.cnt[1][o - 28, s])
        raw28 = (self.raw_tot[o, s] - self.raw_tot[o - 28, s]) / c
        x0 = x[..., 0] + e
        x = np.concatenate([x0[..., None], x[..., 1:], e[..., None], (e - e_recent)[..., None],
                            raw28[..., None], (x0 - raw28)[..., None]], -1).astype(np.float32)
        return x, ctx, ids

    def training(self, rng, n, **kw):
        x, ctx, ids, _, v = super().training(rng, n, **kw)
        return x, ctx, ids, None, v


def run(window, seeds=(0,), steps=8000, bs=320, n=500000, lr=3e-3, wd=5e-3, s1seeds=4, name="m17", p16="sel", global_e=False, plain=False):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    cut = fc + 1
    t0 = time.time()
    E = stage1(dd, P, cut, seeds=tuple(range(s1seeds)), global_e=global_e)
    print(f"  [{window}] stage 1 done {time.time() - t0:.0f}s; E sd {E[-H:].std():.3f}", flush=True)
    hist = ResidHistory(dd, P, cut, E)
    (xt, ct, it), tt, st = hist.test()
    xt, ct, it = (torch.from_numpy(a).to(DEV) for a in (xt, ct, it))
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(1000 + sd)
        # sample (o, t, s) exactly like M11, then take raw-log targets
        lo = max(800, cut - 1000)
        tq = rng.integers(lo, cut, n)
        r_ = rng.random(n) < 0.48
        tq[r_] = rng.integers(max(lo, cut - 290), cut, r_.sum())
        oq = tq - rng.integers(H, size=n)
        sq = rng.integers(NS, size=n)
        keep = hist.opened[tq, sq]
        oq, tq, sq = oq[keep], tq[keep], sq[keep]
        x, c, ids = hist.build(oq, tq, sq)
        y, v = hist.raw_log[tq, sq], hist.valid[tq, sq].astype(np.float32)
        x = torch.from_numpy(x.astype(np.float16)).to(DEV)
        c, ids, y, v = (torch.from_numpy(a).to(DEV) for a in (c, ids, y, v))
        torch.manual_seed(sd)
        net = Net(x.shape[-1], c.shape[-1], int(hist.kind.max()) + 1, hist.staple, not plain).to(DEV)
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
            inc = (yy > 0).float()
            if not plain:
                loss = loss + 0.22 * (F.binary_cross_entropy_with_logits(logit, inc, reduction="none") * vv).sum() / vv.sum() \
                    + 0.14 * (((pos - yy) ** 2) * inc).sum() / inc.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            out = net(xt, ct, it)[0].clamp(0, 18).cpu().numpy()
        M = np.zeros((NS * NF, H), np.float32)
        hh = tt - cut
        for j in range(NF):
            M[st * NF + j, hh] = out[:, j]
        acc += M
        msg = ""
        if window != "test":
            Mz, _ = zero_rule(acc / (i + 1), dd["Y"], fc)
            msg = f" ens{i + 1} {np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)):.5f}"
        print(f"  [{window}] {name} seed {sd} {time.time() - t0:.0f}s{msg}", flush=True)
        del x, c, ids, y, v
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
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=320)
    ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--s1seeds", type=int, default=4)
    ap.add_argument("--name", default="m17")
    ap.add_argument("--global_e", action="store_true")
    ap.add_argument("--plain", action="store_true")
    a = ap.parse_args()
    run(a.window, tuple(int(s) for s in a.seeds.split(",")), a.steps, a.bs, a.n, a.lr, s1seeds=a.s1seeds, name=a.name, global_e=a.global_e, plain=a.plain)
