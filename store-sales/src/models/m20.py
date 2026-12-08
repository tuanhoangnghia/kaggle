"""M20 - deep learning model with DISTRIBUTIONAL heads on the M11 feature set / trunk.

RMSLE is minimised by predicting E[log1p Y]. Instead of regressing log1p(y) directly (M11), M20 predicts a
full predictive distribution and outputs its expectation:
  --head bins : softmax over K fixed bins in log1p space (class 0 = exact zero, then width `delta`),
                trained with cross-entropy on a "two-hot" target (linear split between the two nearest
                bin centres, so the expectation is unbiased). Prediction = sum_k p_k c_k.
  --head zinb : zero-inflated negative binomial on raw sales; NLL loss; prediction = E[log1p Y] computed
                exactly by summing over counts (approximation for large means).
Features, sampling, trunk and the store-traffic auxiliary loss are those of M11 (src/models/m11.py).

Usage: .venv/bin/python -I src/models/m20.py <window> --head bins|zinb [--seeds 0,1] [M11 options]
Writes preds/<name>/<window>.npy (1782 x 16 log1p; zero rule applied).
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
from panel import di, load, p16fix  # noqa: E402
from m11 import DEV, EXCLUDE, H, NF, NS, WINDOWS, History, zero_rule  # noqa: E402


class DistNet(nn.Module):
    """M11 trunk; head outputs `nout` values per (sample, family)."""

    def __init__(self, nfeat, nctx, nkind, staple, nout, d=48, drop=0.05):
        super().__init__()
        self.register_buffer("fid", torch.arange(NF))
        self.register_buffer("staple", torch.from_numpy(staple))
        self.fam = nn.Embedding(NF, 12)
        self.series = nn.Embedding(NS * NF, 6)
        self.store = nn.Embedding(NS, 12)
        self.wd = nn.Embedding(7, 6)
        self.mon = nn.Embedding(12, 4)
        self.kind = nn.Embedding(nkind, 4)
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
        return z, traffic[:, 0]


class BinsHead:
    def __init__(self, delta=0.25, top=12.0):
        self.c = torch.cat([torch.zeros(1), torch.arange(1, int(round(top / delta)) + 1) * delta]).to(DEV)
        self.delta, self.K = delta, len(self.c)

    def init(self, net, x_level_col=0):
        pass

    def target(self, y):
        """two-hot over centres c (c[0]=0, c[k]=k*delta): y=0 -> class 0."""
        pos = (y / self.delta).clamp(0, self.K - 1 - 1e-4)
        lo = pos.floor().long()
        w = pos - lo
        t = torch.zeros(*y.shape, self.K, device=y.device)
        t.scatter_(-1, lo[..., None], (1 - w)[..., None])
        t.scatter_add_(-1, (lo + 1)[..., None], w[..., None])
        return t

    def loss(self, z, y, v, mse=0.0):
        lp = F.log_softmax(z, -1)
        ce = -(self.target(y) * lp).sum(-1)
        loss = (ce * v).sum() / v.sum()
        if mse:
            loss = loss + mse * (((lp.exp() @ self.c - y) ** 2) * v).sum() / v.sum()
        return loss

    def predict(self, z):
        return F.softmax(z, -1) @ self.c


class ZinbHead:
    K = 2048                                            # exact sum over counts 0..K-1 where mass fits

    def __init__(self, mode="zinb"):
        """mode: zinb (zero-inflated NB) | nb (no zero inflation) | poisson (no inflation, alpha -> 0)."""
        self.mode = mode
        self.k = torch.arange(self.K, device=DEV, dtype=torch.float64)
        self.lk = torch.log1p(self.k)

    def init(self, net):
        with torch.no_grad():
            net.skip.weight[1, 0] = 1.0                 # log mu starts at the 28-day log level
            net.skip.bias[0] = -2.0                     # little zero inflation
            net.skip.bias[2] = -1.5                     # log alpha

    def parts(self, z):
        z = z.double()
        logit_pi = z[..., 0]
        log_mu = z[..., 1].clamp(-8, 12)
        log_a = z[..., 2].clamp(-8, 3)
        if self.mode in ("nb", "poisson"):
            logit_pi = torch.full_like(logit_pi, -30.0)
        if self.mode == "poisson":
            log_a = torch.full_like(log_a, -8.0)
        return logit_pi, log_mu, log_a

    def loss(self, z, y, v, mse=0.0):
        logit_pi, log_mu, log_a = self.parts(z)
        yr = torch.expm1(y.double()).clamp(min=0)
        r = torch.exp(-log_a)
        mu = torch.exp(log_mu)
        log_r_rmu = torch.log(r) - torch.logaddexp(torch.log(r), log_mu)       # log(r/(r+mu))
        log_mu_rmu = log_mu - torch.logaddexp(torch.log(r), log_mu)            # log(mu/(r+mu))
        nb = torch.lgamma(yr + r) - torch.lgamma(r) - torch.lgamma(yr + 1) + r * log_r_rmu + yr * log_mu_rmu
        nb0 = r * log_r_rmu
        lpi, l1pi = F.logsigmoid(logit_pi), F.logsigmoid(-logit_pi)
        ll = torch.where(yr <= 0, torch.logaddexp(lpi, l1pi + nb0), l1pi + nb)
        vv = v.double()
        loss = -(ll * vv).sum() / vv.sum()
        if mse:
            loss = loss + mse * (((self.predict(z).float() - y) ** 2) * v).sum() / v.sum()
        del mu
        return loss.float()

    def predict(self, z, chunk=4096):
        logit_pi, log_mu, log_a = self.parts(z)
        shp = log_mu.shape
        lm, la, lp = log_mu.reshape(-1), log_a.reshape(-1), logit_pi.reshape(-1)
        out = torch.empty_like(lm)
        for i in range(0, len(lm), chunk):
            m, a = torch.exp(lm[i:i + chunk]), torch.exp(la[i:i + chunk])
            r = 1 / a
            lr = torch.log(r)[:, None]
            k = self.k[None]
            logp = torch.lgamma(k + r[:, None]) - torch.lgamma(r[:, None]) - torch.lgamma(k + 1) \
                + r[:, None] * (lr - torch.logaddexp(lr, lm[i:i + chunk, None])) \
                + k * (lm[i:i + chunk, None] - torch.logaddexp(lr, lm[i:i + chunk, None]))
            p = torch.exp(logp)
            mass = p.sum(1)
            exact = (p * self.lk).sum(1)
            var = m + m * m * a
            approx = torch.log1p(m) - var / (2 * (1 + m) ** 2)
            e = torch.where(mass > 0.999, exact / mass, approx)
            out[i:i + chunk] = torch.sigmoid(-lp[i:i + chunk]) * e
        return out.reshape(shp).float()


def run(window, head="bins", seeds=(0,), steps=4000, bs=80, n=90000, lr=1.8e-3, wd=5e-3, d=48, drop=0.05,
        recent_frac=0.48, span=1000, name=None, p16="sel", extra=False, lo_min=800, delta=0.25, mse=0.0,
        hurdle_feats=True):
    name = name or f"m20_{head}"
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=hurdle_feats, extra=extra)
    (xt, ct, it), tt, st = hist.test()
    xt, ct, it = (torch.from_numpy(a).to(DEV) for a in (xt, ct, it))
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    hd = BinsHead(delta) if head == "bins" else ZinbHead(head)
    nout = hd.K if head == "bins" else 3
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(1000 + sd)
        x, c, ids, y, v = hist.training(rng, n, span=span, recent_frac=recent_frac, lo_min=lo_min)
        x = torch.from_numpy(x.astype(np.float16)).to(DEV)
        c, ids, y, v = (torch.from_numpy(a).to(DEV) for a in (c, ids, y, v))
        torch.manual_seed(sd)
        net = DistNet(x.shape[-1], c.shape[-1], int(hist.kind.max()) + 1, hist.staple, nout, d, drop).to(DEV)
        if head != "bins":
            hd.init(net)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        for _ in range(steps):
            b = torch.randint(len(x), (bs,), device=DEV, generator=gen)
            xx, yy, vv = x[b].float(), y[b], v[b]
            z, traffic = net(xx, c[b], ids[b])
            loss = hd.loss(z, yy, vv, mse)
            ty = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
            loss = loss + 0.12 * ((traffic - ty) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            outs = [hd.predict(net(xt[j:j + 216], ct[j:j + 216], it[j:j + 216])[0]) for j in range(0, len(xt), 216)]
            out = torch.cat(outs).clamp(0, 18).cpu().numpy()                     # (16*54, 33)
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
    ap.add_argument("--head", default="bins")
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
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--mse", type=float, default=0.0)
    a = ap.parse_args()
    run(a.window, a.head, tuple(int(s) for s in a.seeds.split(",")), a.steps, a.bs, a.n, a.lr, a.wd, a.d, a.drop,
        a.recent_frac, a.span, a.name, a.p16, a.extra, a.lo_min, a.delta, a.mse)
