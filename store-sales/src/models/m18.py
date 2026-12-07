"""M18 - deep learning model: M14 (per-series family-gated residual MLP) + raw-sequence CNN.

Each row = (store, family, origin, target). Besides the M11/M14 statistical features, a small
temporal CNN reads the last L days of that series (log sales minus its 28-day level, open flag,
promotion) gathered on the GPU per batch; its embedding is added to the MLP's hidden state
(zero-initialised, so training starts from M14).

Usage: .venv/bin/python -I src/models/m18.py <window> [--seeds 0,1] [--n 400000] [--steps 20000] [--L 28] [--hurdle]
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
from m14 import GatedMLP, rows  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class SeqGated(GatedMLP):
    def __init__(self, nin, L, width=128, drop=0.06, hurdle=False, emb=24):
        super().__init__(nin, width, drop, hurdle)
        self.L = L
        self.conv = nn.Sequential(nn.Conv1d(3, 24, 7, padding=3), nn.GELU(),
                                  nn.Conv1d(24, 24, 5, padding=4, dilation=2), nn.GELU(),
                                  nn.Conv1d(24, emb, 3, padding=1))
        self.seq_in = nn.Linear(2 * emb, width)
        nn.init.zeros_(self.seq_in.weight)
        nn.init.zeros_(self.seq_in.bias)

    def forward(self, x, c, seq):
        z = self.conv(seq)
        e = torch.cat([z[:, :, -1], z.mean(2)], 1)
        h = self.proj(torch.cat([x, *[m(c[:, j]) for j, m in enumerate(self.emb)]], 1)) + self.seq_in(e)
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


def gather(LOG, VAL, SCH, o, s, f, mu, L):
    """Rows (o, s, f) -> B x 3 x L: (log - mu) * valid, valid, promo over days o-L .. o-1."""
    idx = o[:, None] - L + torch.arange(L, device=DEV)[None]
    lg = LOG[idx, s[:, None], f[:, None]]
    vl = VAL[idx, s[:, None], f[:, None]]
    pr = SCH[idx, s[:, None], f[:, None]]
    return torch.stack([(lg - mu[:, None]) * vl, vl, pr], 1)


def run(window, seeds=(0,), n=400000, steps=20000, bs=1536, lr=1.4e-3, wd=8e-3, width=128, L=28,
        name="m18", p16="sel", hurdle=False):
    dd = load()
    fc = di(WINDOWS[window])
    cut = fc + 1
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, cut, hurdle=True)
    LOG = torch.from_numpy(hist.log).to(DEV)
    VAL = torch.from_numpy(hist.valid.astype(np.float32)).to(DEV)
    SCH = torch.from_numpy(hist.sched).to(DEV)
    (xt, ct, it), tt, st = hist.test()
    Xt, Ct = rows(xt, ct, it)
    nt = len(tt)
    ot_r = torch.full((nt * NF,), cut, device=DEV, dtype=torch.long)
    st_r = torch.from_numpy(np.repeat(st, NF)).to(DEV)
    ft_r = torch.from_numpy(np.tile(np.arange(NF), nt)).to(DEV)
    mut = torch.from_numpy(Xt[:, 0].copy()).to(DEV)
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(500 + sd)
        lo = max(800, cut - 1000)
        t = rng.integers(lo, cut, n)
        r = rng.random(n) < 0.42
        t[r] = rng.integers(max(lo, cut - 290), cut, r.sum())
        o = t - rng.integers(H, size=n)
        s = rng.integers(NS, size=n)
        keep = hist.opened[t, s]
        o, t, s = o[keep], t[keep], s[keep]
        x, c, ids = hist.build(o, t, s)
        X, C = rows(x, c, ids)
        y = hist.log[t, s].reshape(-1)
        v = hist.valid[t, s].reshape(-1)
        orow, srow, frow = np.repeat(o, NF)[v], np.repeat(s, NF)[v], np.tile(np.arange(NF), len(o))[v]
        X, C, y = X[v], C[v], y[v]
        del x, c, ids
        mu = X.mean(0)
        sdv = X.std(0).clip(0.05)
        lvl = torch.from_numpy(X[:, 0].astype(np.float32)).to(DEV)          # raw 28-day level per row
        xg = torch.from_numpy(np.clip((X - mu) / sdv, -12, 12).astype(np.float16)).to(DEV)
        cg, yg = torch.from_numpy(C.astype(np.int64)).to(DEV), torch.from_numpy(y).to(DEV)
        og, sg, fg = (torch.from_numpy(a.astype(np.int64)).to(DEV) for a in (orow, srow, frow))
        del X, C
        xtg = torch.from_numpy(np.clip((Xt - mu) / sdv, -12, 12).astype(np.float32)).to(DEV)
        ctg = torch.from_numpy(Ct.astype(np.int64)).to(DEV)
        torch.manual_seed(sd)
        net = SeqGated(xg.shape[1], L, width, hurdle=hurdle).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=6.5e-5)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        for _ in range(steps):
            b = torch.randint(len(yg), (bs,), device=DEV, generator=gen)
            seq = gather(LOG, VAL, SCH, og[b], sg[b], fg[b], lvl[b], L)
            loss = ((net(xg[b].float(), cg[b], seq) - yg[b]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            outs = []
            for j in range(0, len(xtg), 8192):
                seq = gather(LOG, VAL, SCH, ot_r[j:j + 8192], st_r[j:j + 8192], ft_r[j:j + 8192], mut[j:j + 8192], L)
                outs.append(net(xtg[j:j + 8192], ctg[j:j + 8192], seq))
            out = torch.cat(outs).clamp(0, 18).cpu().numpy().reshape(-1, NF)
        M = np.zeros((NS * NF, H), np.float32)
        hh = tt - cut
        for j in range(NF):
            M[st * NF + j, hh] = out[:, j]
        acc += M
        msg = ""
        if window != "test":
            Mz, _ = zero_rule(acc / (i + 1), dd["Y"], fc)
            msg = f" ens{i + 1} {np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)):.5f}"
        print(f"  [{window}] {name} seed {sd} {time.time() - t0:.0f}s rows {len(yg):,}{msg}", flush=True)
        del xg, cg, yg, og, sg, fg, lvl
    M = (acc / len(seeds)).astype(np.float32)
    first = (np.nan_to_num(dd["Y"][:, :fc + 1]) > 0).any(1)
    M[~first] = 0
    od = ROOT / "preds" / name
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(od / f"{window}.npy", Mz)
    if window != "test":
        print(f"[{window}] {name} RMSLE {np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)):.5f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--L", type=int, default=28)
    ap.add_argument("--name", default="m18")
    ap.add_argument("--hurdle", action="store_true")
    a = ap.parse_args()
    run(a.window, tuple(int(s) for s in a.seeds.split(",")), a.n, a.steps, L=a.L, name=a.name, hurdle=a.hurdle)
