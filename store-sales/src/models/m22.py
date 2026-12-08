"""M22 - deep learning model: M14 per-series family-gated MLP with the DISTRIBUTIONAL heads of M20.

Each row = (store, family, origin, target) with the M11 statistical features (as M14); the output is a
predictive distribution (bins softmax or ZINB, see src/models/m20.py) and the prediction is E[log1p Y].

Usage: .venv/bin/python -I src/models/m22.py <window> --head bins|zinb [--seeds 0,1] [--n 400000] [--steps 20000]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from m11 import EXCLUDE, NF, NS, WINDOWS, H, History, zero_rule  # noqa: E402
from m14 import rows  # noqa: E402
from m20 import DEV, BinsHead, ZinbHead  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


class GatedDist(nn.Module):
    def __init__(self, nin, nout, width=128, drop=0.06):
        super().__init__()
        self.nout = nout
        sizes, dims = (NS, NF, NS * NF, 7, 12), (12, 16, 8, 6, 4)
        self.emb = nn.ModuleList(nn.Embedding(a, b) for a, b in zip(sizes, dims))
        self.proj = nn.Linear(nin + sum(dims), width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                                   nn.Dropout(drop), nn.Linear(width, width)) for _ in range(2)])
        self.gate = nn.Embedding(NF, 2 * width)
        nn.init.zeros_(self.gate.weight)
        self.hid = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU())
        self.out = nn.Linear(nin + 64, nout)
        self.fam_read = nn.Embedding(NF, 64 * nout)
        nn.init.zeros_(self.fam_read.weight)

    def forward(self, x, c):
        h = self.proj(torch.cat([x, *[e(c[:, j]) for j, e in enumerate(self.emb)]], 1))
        g = 1.0 + self.gate(c[:, 1]).tanh()
        for b, gg in zip(self.blocks, g.chunk(2, 1)):
            h = h + b(h) * gg
        f = self.hid(h)
        o = self.out(torch.cat([x, f], 1))
        r = self.fam_read(c[:, 1]).view(-1, self.nout, 64)
        return o + (f[:, None, :] * r).sum(-1)


def run(window, head="bins", seeds=(0,), n=400000, steps=20000, bs=1536, lr=1.4e-3, wd=8e-3, width=128, name=None,
        p16="sel", delta=0.25, lo_min=800):
    name = name or f"m22_{head}"
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=True)
    (xt, ct, it), tt, st = hist.test()
    Xt, Ct = rows(xt, ct, it)
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    hd = BinsHead(delta) if head == "bins" else ZinbHead(head)
    nout = hd.K if head == "bins" else 3
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(500 + sd)
        x, c, ids, y, v = hist.training(rng, n, recent_frac=0.42, lo_min=lo_min)
        X, C = rows(x, c, ids)
        y, v = y.reshape(-1), v.reshape(-1) > 0
        X, C, y = X[v], C[v], y[v]
        mu = X.mean(0)
        sdv = X.std(0).clip(0.05)
        Xn = np.clip((X - mu) / sdv, -12, 12)
        xg = torch.from_numpy(Xn.astype(np.float16)).to(DEV)
        cg, yg = (torch.from_numpy(a).to(DEV) for a in (C.astype(np.int64), y))
        xtg = torch.from_numpy(np.clip((Xt - mu) / sdv, -12, 12).astype(np.float32)).to(DEV)
        ctg = torch.from_numpy(Ct.astype(np.int64)).to(DEV)
        torch.manual_seed(sd)
        net = GatedDist(X.shape[1], nout, width).to(DEV)
        with torch.no_grad():
            if head != "bins":                       # log mu starts at the 28-day log level (feature 0)
                net.out.weight.zero_()
                net.out.weight[1, 0] = float(sdv[0])
                net.out.bias.copy_(torch.tensor([-2.0, float(mu[0]), -1.5]))
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=6.5e-5)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        ones = torch.ones(bs, device=DEV)
        for _ in range(steps):
            b = torch.randint(len(yg), (bs,), device=DEV, generator=gen)
            loss = hd.loss(net(xg[b].float(), cg[b]), yg[b], ones)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            out = torch.cat([hd.predict(net(xtg[j:j + 8192], ctg[j:j + 8192])) for j in range(0, len(xtg), 8192)])
            out = out.clamp(0, 18).cpu().numpy().reshape(-1, NF)
        M = np.zeros((NS * NF, H), np.float32)
        hh = tt - (fc + 1)
        for j in range(NF):
            M[st * NF + j, hh] = out[:, j]
        acc += M
        msg = ""
        if window != "test":
            Mz, _ = zero_rule(acc / (i + 1), dd["Y"], fc)
            msg = f" ens{i + 1} {np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)):.5f}"
        print(f"  [{window}] {name} seed {sd} {time.time() - t0:.0f}s rows {len(yg):,}{msg}", flush=True)
        del xg, cg, yg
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
    ap.add_argument("--head", default="bins")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--name", default=None)
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--lo_min", type=int, default=800, help="first training target day index (1461 = 2017-01-01)")
    a = ap.parse_args()
    run(a.window, a.head, tuple(int(s) for s in a.seeds.split(",")), a.n, a.steps, a.bs, a.lr, width=a.width,
        name=a.name, delta=a.delta, lo_min=a.lo_min)
