"""M25 - deep learning model: M16 trunk (M11 statistics + temporal CNN over the raw last-L-days sequence)
with the count-likelihood heads of M20 (zinb | nb | poisson); prediction = E[log1p Y].

Usage: .venv/bin/python -I src/models/m25.py <window> [--head zinb] [--seeds ...] [--L 28] [--lo_min 800]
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
from m16 import gather_seq  # noqa: E402
from m20 import DEV, DistNet, ZinbHead  # noqa: E402
from panel import di, load, p16fix  # noqa: E402


class SeqDist(DistNet):
    def __init__(self, nfeat, nctx, nkind, staple, L, nout=3, d=48, drop=0.05, emb=24):
        super().__init__(nfeat, nctx, nkind, staple, nout, d, drop)
        self.L = L
        self.conv = nn.Sequential(nn.Conv1d(3, 24, 7, padding=3), nn.GELU(),
                                  nn.Conv1d(24, 24, 5, padding=4, dilation=2), nn.GELU(),
                                  nn.Conv1d(24, emb, 3, padding=1))
        self.seq_local = nn.Linear(2 * emb, d)
        self.seq_ctx = nn.Linear(2 * emb, d)
        nn.init.zeros_(self.seq_local.weight)
        nn.init.zeros_(self.seq_ctx.weight)

    def forward(self, x, ctx, ids, seq):
        B = x.shape[0]
        h = self.conv(seq.reshape(B * NF, 3, self.L))
        e = torch.cat([h[:, :, -1], h.mean(2)], 1).reshape(B, NF, -1)
        fe = self.fam(self.fid).expand(B, -1, -1)
        se = self.series(ids[:, 0, None] * NF + self.fid)
        loc = self.local(torch.cat([x, fe, se], -1)) + self.seq_local(e)
        sw = self.sw(x[:, :, [0, 1, 10, 13]].flatten(1))
        c = self.ctx(torch.cat([ctx, self.store(ids[:, 0]), self.wd(ids[:, 1]), self.mon(ids[:, 2]),
                                self.kind(ids[:, 3]), sw], 1)) + self.seq_ctx(e.mean(1))
        traffic = self.traffic(c)
        hh = loc + c[:, None]
        hh = hh + self.hidden(hh)
        z = self.skip(x) + self.out(torch.cat([hh, traffic[:, None].expand(-1, NF, 1)], -1)) \
            + torch.einsum("bfd,fkd->bfk", hh, self.readout)
        return z, traffic[:, 0]


def run(window, head="zinb", seeds=(0,), steps=8000, bs=320, n=500000, lr=3e-3, wd=5e-3, L=28, name=None,
        p16="sel", lo_min=800):
    name = name or f"m25_{head}"
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    t0 = time.time()
    hist = History(dd, P, fc + 1, hurdle=True)
    LOG = torch.from_numpy(hist.log).to(DEV)
    VAL = torch.from_numpy(hist.valid.astype(np.float32)).to(DEV)
    SCH = torch.from_numpy(hist.sched).to(DEV)
    (xt, ct, it), tt, st = hist.test()
    xt_g, ct_g, it_g = (torch.from_numpy(a).to(DEV) for a in (xt, ct, it))
    ot_g = torch.full((len(tt),), hist.cut, device=DEV, dtype=torch.long)
    st_g = torch.from_numpy(st).to(DEV)
    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    hd = ZinbHead(head)
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(1000 + sd)
        lo = max(lo_min, L + 1)
        t = rng.integers(lo, hist.cut, n)
        r = rng.random(n) < 0.48
        t[r] = rng.integers(max(lo, hist.cut - 290), hist.cut, r.sum())
        o = t - rng.integers(H, size=n)
        s = rng.integers(NS, size=n)
        keep = hist.opened[t, s] & (o > L)
        o, t, s = o[keep], t[keep], s[keep]
        x, c, ids = hist.build(o, t, s)
        y, v = hist.log[t, s], hist.valid[t, s].astype(np.float32)
        x = torch.from_numpy(x.astype(np.float16)).to(DEV)
        c, ids, y, v = (torch.from_numpy(a).to(DEV) for a in (c, ids, y, v))
        og, sg = torch.from_numpy(o).to(DEV), torch.from_numpy(s).to(DEV)
        torch.manual_seed(sd)
        net = SeqDist(x.shape[-1], c.shape[-1], int(hist.kind.max()) + 1, hist.staple, L).to(DEV)
        hd.init(net)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        for _ in range(steps):
            b = torch.randint(len(x), (bs,), device=DEV, generator=gen)
            xx, yy, vv = x[b].float(), y[b], v[b]
            seq = gather_seq(LOG, VAL, SCH, og[b], sg[b], xx[:, :, 0], L)
            z, traffic = net(xx, c[b], ids[b], seq)
            loss = hd.loss(z, yy, vv)
            ty = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
            loss = loss + 0.12 * ((traffic - ty) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            outs = []
            for j in range(0, len(xt_g), 216):
                seq = gather_seq(LOG, VAL, SCH, ot_g[j:j + 216], st_g[j:j + 216], xt_g[j:j + 216, :, 0], L)
                outs.append(hd.predict(net(xt_g[j:j + 216], ct_g[j:j + 216], it_g[j:j + 216], seq)[0]))
            out = torch.cat(outs).clamp(0, 18).cpu().numpy()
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
        del x, c, ids, y, v, og, sg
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
    ap.add_argument("--head", default="zinb")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=320)
    ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--L", type=int, default=28)
    ap.add_argument("--name", default=None)
    ap.add_argument("--lo_min", type=int, default=800)
    a = ap.parse_args()
    run(a.window, a.head, tuple(int(x) for x in a.seeds.split(",")), a.steps, a.bs, a.n, a.lr, L=a.L, name=a.name,
        lo_min=a.lo_min)
