"""M14 - deep learning model: per-series family-gated residual MLP on the M11 statistical features.

Unlike M10/M11 (one sample = a whole store, 33 families jointly), one sample here is a single
(store, family, origin, target) row; family-specific gates scale two residual blocks and a family
readout adds a per-family correction. Idea from the "direct" net of rouaanaim's notebook; our code.

Usage: .venv/bin/python -I src/models/m14.py <window> [--seeds 0,1] [--n 40000] [--steps 2600]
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
from m11 import EXCLUDE, NF, NS, WINDOWS, H, History, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rows(x, ctx, ids):
    n = x.shape[0]
    X = np.concatenate([x.reshape(n * NF, -1), np.repeat(ctx, NF, 0)], 1).astype(np.float32)
    fam = np.tile(np.arange(NF), n)
    st = np.repeat(ids[:, 0], NF)
    cat = np.stack([st, fam, st * NF + fam, np.repeat(ids[:, 1], NF), np.repeat(ids[:, 2], NF)], 1)
    return X, cat


class GatedMLP(nn.Module):
    def __init__(self, nin, width=128, drop=0.06, hurdle=False):
        super().__init__()
        self.hurdle = hurdle
        no = 2 if hurdle else 1
        sizes, dims = (NS, NF, NS * NF, 7, 12), (12, 16, 8, 6, 4)
        self.emb = nn.ModuleList(nn.Embedding(a, b) for a, b in zip(sizes, dims))
        self.proj = nn.Linear(nin + sum(dims), width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                                   nn.Dropout(drop), nn.Linear(width, width)) for _ in range(2)])
        self.gate = nn.Embedding(NF, 2 * width)
        nn.init.zeros_(self.gate.weight)
        self.hid = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU())
        self.out = nn.Linear(nin + 64, no)
        self.fam_read = nn.Embedding(NF, 64 * no)
        nn.init.zeros_(self.fam_read.weight)
        if hurdle:
            with torch.no_grad():
                self.out.bias[0] = 2.0

    def forward(self, x, c):
        h = self.proj(torch.cat([x, *[e(c[:, j]) for j, e in enumerate(self.emb)]], 1))
        g = 1.0 + self.gate(c[:, 1]).tanh()
        for b, gg in zip(self.blocks, g.chunk(2, 1)):
            h = h + b(h) * gg
        f = self.hid(h)
        o = self.out(torch.cat([x, f], 1))
        if not self.hurdle:
            return o.squeeze(1) + (f * self.fam_read(c[:, 1])).sum(1)
        r = self.fam_read(c[:, 1]).view(-1, 2, 64)
        o = o + (f[:, None, :] * r).sum(-1)
        return torch.sigmoid(o[:, 0]) * F.softplus(o[:, 1])


def run(window, seeds=(0,), n=40000, steps=2600, bs=1536, lr=1.4e-3, wd=8e-3, width=128, name="m14", p16="sel", hurdle=False):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=True)
    (xt, ct, it), tt, st = hist.test()
    Xt, Ct = rows(xt, ct, it)
    # raw 28-day level (feature 0) is kept unscaled as a residual base
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(500 + sd)
        x, c, ids, y, v = hist.training(rng, n, recent_frac=0.42)
        X, C = rows(x, c, ids)
        y, v = y.reshape(-1), v.reshape(-1) > 0
        X, C, y = X[v], C[v], y[v]
        mu = X.mean(0)
        sdv = X.std(0).clip(0.05)
        Xn = np.clip((X - mu) / sdv, -12, 12)
        xg = torch.from_numpy(Xn.astype(np.float16)).to(DEV)   # half storage, cast per batch
        cg, yg = (torch.from_numpy(a).to(DEV) for a in (C.astype(np.int64), y))
        xtg = torch.from_numpy(np.clip((Xt - mu) / sdv, -12, 12).astype(np.float32)).to(DEV)
        ctg = torch.from_numpy(Ct.astype(np.int64)).to(DEV)
        torch.manual_seed(sd)
        net = GatedMLP(X.shape[1], width, hurdle=hurdle).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=6.5e-5)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        for _ in range(steps):
            b = torch.randint(len(yg), (bs,), device=DEV, generator=gen)
            loss = ((net(xg[b].float(), cg[b]) - yg[b]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            out = net(xtg, ctg).clamp(0, 18).cpu().numpy().reshape(-1, NF)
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
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--bs", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--name", default="m14")
    ap.add_argument("--hurdle", action="store_true")
    a = ap.parse_args()
    run(a.window, tuple(int(s) for s in a.seeds.split(",")), a.n, a.steps, a.bs, a.lr, width=a.width, name=a.name, hurdle=a.hurdle)
