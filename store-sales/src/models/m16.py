"""M16 - deep learning model: M11 (store-level statistics, hurdle head) + raw-sequence encoder.

Adds to M11 a temporal CNN over the last L days of each family's log sales (minus its 28-day level)
and promotion schedule, gathered on the GPU per batch from the panel tensors. The per-family sequence
embedding feeds the family-local branch; its mean over families feeds the store context.

Usage: .venv/bin/python -I src/models/m16.py <window> [--seeds ...] [--L 28] (+ M11 big-model defaults)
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
from m11 import EXCLUDE, NF, NS, WINDOWS, H, History, Net, zero_rule  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class SeqNet(Net):
    def __init__(self, nfeat, nctx, nkind, staple, L, d=48, drop=0.05, emb=24):
        super().__init__(nfeat, nctx, nkind, staple, True, d, drop)
        self.L = L
        self.conv = nn.Sequential(nn.Conv1d(3, 24, 7, padding=3), nn.GELU(),
                                  nn.Conv1d(24, 24, 5, padding=4, dilation=2), nn.GELU(),
                                  nn.Conv1d(24, emb, 3, padding=1))
        self.seq_local = nn.Linear(2 * emb, d)
        self.seq_ctx = nn.Linear(2 * emb, d)
        nn.init.zeros_(self.seq_local.weight)
        nn.init.zeros_(self.seq_ctx.weight)

    def seq_embed(self, seq):                    # seq: B x 33 x 3 x L
        B = seq.shape[0]
        h = self.conv(seq.reshape(B * NF, 3, self.L))
        e = torch.cat([h[:, :, -1], h.mean(2)], 1).reshape(B, NF, -1)
        return e

    def forward(self, x, ctx, ids, seq):
        e = self.seq_embed(seq)
        B = x.shape[0]
        fe = self.fam(self.fid).expand(B, -1, -1)
        se = self.series(ids[:, 0, None] * NF + self.fid)
        loc = self.local(torch.cat([x, fe, se], -1)) + self.seq_local(e)
        sw = self.sw(x[:, :, [0, 1, 10, 13]].flatten(1))
        c = self.ctx(torch.cat([ctx, self.store(ids[:, 0]), self.wd(ids[:, 1]), self.mon(ids[:, 2]),
                                self.kind(ids[:, 3]), sw], 1)) + self.seq_ctx(e.mean(1))
        traffic = self.traffic(c)
        h = loc + c[:, None]
        h = h + self.hidden(h)
        z = self.skip(x) + self.out(torch.cat([h, traffic[:, None].expand(-1, NF, 1)], -1)) \
            + torch.einsum("bfd,fkd->bfk", h, self.readout)
        return torch.sigmoid(z[..., 0]) * F.softplus(z[..., 1]), z[..., 0], F.softplus(z[..., 1]), traffic[:, 0]


def gather_seq(LOG, VAL, SCH, o, s, mu, L):
    """o, s: (B,) long; mu: (B,33) 28-day level. Returns B x 33 x 3 x L (log-mu, valid, promo)."""
    idx = o[:, None] - L + torch.arange(L, device=DEV)[None]          # B x L, all < o
    lg = LOG[idx, s[:, None]]                                          # B x L x 33
    vl = VAL[idx, s[:, None]]
    pr = SCH[idx, s[:, None]]
    seq = torch.stack([(lg - mu[:, None]) * vl, vl, pr], 1)            # B x 3 x L x 33
    return seq.permute(0, 3, 1, 2).contiguous()


def run(window, seeds=(0,), steps=8000, bs=320, n=500000, lr=3e-3, wd=5e-3, L=28, name="m16", p16="sel"):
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
    acc = np.zeros((NS * NF, H))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(1000 + sd)
        lo = 800
        t = rng.integers(lo, hist.cut, n)
        r = rng.random(n) < 0.48
        t[r] = rng.integers(max(lo, hist.cut - 290), hist.cut, r.sum())
        o = t - rng.integers(H, size=n)
        s = rng.integers(NS, size=n)
        keep = hist.opened[t, s]
        o, t, s = o[keep], t[keep], s[keep]
        x, c, ids = hist.build(o, t, s)
        y, v = hist.log[t, s], hist.valid[t, s].astype(np.float32)
        x = torch.from_numpy(x.astype(np.float16)).to(DEV)
        c, ids, y, v = (torch.from_numpy(a).to(DEV) for a in (c, ids, y, v))
        og, sg = torch.from_numpy(o).to(DEV), torch.from_numpy(s).to(DEV)
        torch.manual_seed(sd)
        net = SeqNet(x.shape[-1], c.shape[-1], int(hist.kind.max()) + 1, hist.staple, L).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
        gen = torch.Generator(device=DEV).manual_seed(sd)
        for _ in range(steps):
            b = torch.randint(len(x), (bs,), device=DEV, generator=gen)
            xx, yy, vv = x[b].float(), y[b], v[b]
            seq = gather_seq(LOG, VAL, SCH, og[b], sg[b], xx[:, :, 0], L)
            pred, logit, pos, traffic = net(xx, c[b], ids[b], seq)
            loss = (((pred - yy) ** 2) * vv).sum() / vv.sum()
            ty = (yy[:, net.staple] - xx[:, net.staple, 0]).mean(-1)
            inc = (yy > 0).float()
            loss = loss + 0.12 * ((traffic - ty) ** 2).mean() \
                + 0.22 * (F.binary_cross_entropy_with_logits(logit, inc, reduction="none") * vv).sum() / vv.sum() \
                + 0.14 * (((pos - yy) ** 2) * inc).sum() / inc.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            seq = gather_seq(LOG, VAL, SCH, ot_g, st_g, xt_g[:, :, 0], L)
            out = net(xt_g, ct_g, it_g, seq)[0].clamp(0, 18).cpu().numpy()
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
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=320)
    ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--L", type=int, default=28)
    ap.add_argument("--name", default="m16")
    a = ap.parse_args()
    run(a.window, tuple(int(x) for x in a.seeds.split(",")), a.steps, a.bs, a.n, a.lr, L=a.L, name=a.name)
