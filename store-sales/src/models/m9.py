"""M9 - deep learning model: WaveNet-style dilated causal CNN encoder + per-horizon MLP decoder.

Direct multi-horizon (16 days), trained on GPU with random (series, cutoff) samples drawn on the fly
from the panel tensors (every day from 2014-06 to the window cutoff is a possible cutoff).

Usage: .venv/bin/python -I src/models/m9.py <window> [--seeds 0,1,2] [--steps N] [--name m9] [--p16 sel]
Writes preds/<name>/<window>.npy (1782 x 16 log1p, zero rule applied) and <window>_raw.npy.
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
from panel import DATES, di, load, p16fix  # noqa: E402

WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15",
           "test": "2017-08-15"}
EXCLUDE = {"B": [18, 25]}
EQ0, EQ1 = di("2016-04-16"), di("2016-05-31")
H = 16
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def zero_rule(pred, Y, c, days=21):
    dead = np.nansum(np.nan_to_num(Y[:, c - days + 1:c + 1]), axis=1) == 0
    pred = pred.copy()
    pred[dead] = 0
    return pred, dead


# ----------------------------------------------------------------------------- data
class Panel:
    """All per-(series, day) channels as one GPU tensor FE[S, T, C]."""
    # channel layout
    Y, M, PR, HOL0 = 0, 1, 2, 3          # HOL0..HOL0+6
    YLY, MLY, SAG, FAG = 10, 11, 12, 13  # last-year value/mask, store/family aggregates
    DOW0 = 14                            # 14..20 one-hot day of week
    DOM, PAY, APAY, DS, DC, PRLY = 21, 22, 23, 24, 25, 26
    NC = 27
    UNKNOWN_FUTURE = (0, 1, 12, 13)

    def __init__(self, d, P, fc):
        Y = d["Y"].copy()
        Y[:, fc + 1:] = np.nan                 # nothing after the cutoff is known
        S, T = Y.shape
        keys = d["keys"]
        st = d["stores"].set_index("store_nbr")
        self.store = (keys.store_nbr.values - 1).astype(np.int64)
        fam_codes = {f: i for i, f in enumerate(sorted(keys.family.unique()))}
        self.fam = keys.family.map(fam_codes).values.astype(np.int64)
        self.cluster = st.loc[keys.store_nbr, "cluster"].values.astype(np.int64) - 1
        self.stype = np.unique(st.type.values, return_inverse=True)[1][self.store]
        self.city = np.unique(st.city.values, return_inverse=True)[1][self.store]
        m = ~np.isnan(Y)
        y0 = np.nan_to_num(Y)
        fe = np.zeros((S, T, self.NC), np.float32)
        fe[..., self.Y] = y0
        fe[..., self.M] = m
        fe[..., self.PR] = np.log1p(np.clip(P, 0, None))
        fe[..., self.HOL0:self.HOL0 + 7] = d["HOL"][self.store]
        ly = np.zeros_like(y0)
        lym = np.zeros_like(y0)
        ly[:, 364:] = y0[:, :-364]
        lym[:, 364:] = m[:, :-364]
        fe[..., self.YLY] = ly
        fe[..., self.MLY] = lym
        prly = np.zeros_like(y0)
        prly[:, 364:] = fe[:, :-364, self.PR]
        fe[..., self.PRLY] = prly
        # aggregates (nan-mean over observed cells)
        for ch, grp in ((self.SAG, self.store), (self.FAG, self.fam)):
            agg = np.zeros_like(y0)
            for g in np.unique(grp):
                r = grp == g
                cnt = m[r].sum(0)
                agg[r] = (y0[r].sum(0) / np.maximum(cnt, 1))[None, :]
            fe[..., ch] = agg
        dow = DATES.day_of_week.values
        fe[..., self.DOW0:self.DOW0 + 7] = np.eye(7, dtype=np.float32)[dow][None]
        fe[..., self.DOM] = (DATES.day.values / 31.0)[None]
        fe[..., self.PAY] = ((DATES.day.values == 15) | DATES.is_month_end)[None]
        fe[..., self.APAY] = np.isin(DATES.day.values, (1, 16))[None]
        doy = 2 * np.pi * DATES.day_of_year.values / 365.25
        fe[..., self.DS] = np.sin(doy)[None]
        fe[..., self.DC] = np.cos(doy)[None]
        self.FE = torch.from_numpy(fe).to(DEV)
        tgt_ok = m.copy()
        tgt_ok[:, EQ0:EQ1 + 1] = False
        self.TOK = torch.from_numpy(tgt_ok).to(DEV)
        first = np.where(m & (y0 > 0), np.arange(T)[None], 10 ** 6).min(1)
        self.first_sale = torch.from_numpy(first).to(DEV)
        self.static = {k: torch.from_numpy(v).to(DEV) for k, v in dict(
            store=self.store, fam=self.fam, cluster=self.cluster, stype=self.stype, city=self.city).items()}
        self.fc = fc
        self.S, self.T = S, T


def make_batch(pn: Panel, s, c, L):
    """s, c: LongTensors (B,). Returns dict of model inputs and target/mask."""
    ar = torch.arange(L, device=DEV)
    hidx = c[:, None] - L + 1 + ar[None]
    fidx = c[:, None] + 1 + torch.arange(H, device=DEV)[None]
    fidx_c = fidx.clamp(max=pn.T - 1)
    xh = pn.FE[s[:, None], hidx]                          # B L C
    xf = pn.FE[s[:, None], fidx_c].clone()                # B H C
    y = xh[..., Panel.Y]
    m = xh[..., Panel.M]
    m28 = m[:, -28:]
    lvl = (y[:, -28:] * m28).sum(1) / m28.sum(1).clamp(min=1)
    yly, mly = xh[..., Panel.YLY], xh[..., Panel.MLY]
    lvl_ly = (yly[:, -28:] * mly[:, -28:]).sum(1) / mly[:, -28:].sum(1).clamp(min=1)
    has_ly = (mly[:, -28:].sum(1) > 0).float()
    xh = xh.clone()
    xh[..., Panel.Y] = (y - lvl[:, None]) * m
    xh[..., Panel.YLY] = (yly - lvl_ly[:, None]) * mly
    for ch in (Panel.SAG, Panel.FAG):
        a = xh[..., ch]
        xh[..., ch] = a - a[:, -28:].mean(1, keepdim=True)
    xf[..., list(Panel.UNKNOWN_FUTURE)] = 0
    xf[..., Panel.YLY] = (xf[..., Panel.YLY] - lvl_ly[:, None]) * xf[..., Panel.MLY]
    # statics
    std28 = torch.sqrt((((y[:, -28:] - lvl[:, None]) ** 2) * m28).sum(1) / m28.sum(1).clamp(min=1))
    zero28 = (((y[:, -28:] == 0) & (m28 > 0)).float().sum(1)) / m28.sum(1).clamp(min=1)
    nz = (y > 0) & (m > 0)
    last_sale = torch.where(nz.any(1), L - 1 - torch.argmax(nz.float().flip(1), 1), torch.full_like(c, L))
    age = (c - pn.first_sale[s]).clamp(-1, 2000).float()
    pr_h = xh[..., Panel.PR][:, -56:].mean(1)
    num = torch.stack([lvl, lvl_ly - lvl, has_ly, std28, zero28, torch.log1p(last_sale.float()),
                       torch.log1p(age.clamp(min=0)), pr_h], 1)
    tgt = pn.FE[s[:, None], fidx_c, Panel.Y]
    tok = pn.TOK[s[:, None], fidx_c] & (fidx <= pn.fc) & (fidx < pn.T)
    cat = {k: v[s] for k, v in pn.static.items()}
    return dict(xh=xh, xf=xf, num=num, cat=cat, lvl=lvl, tgt=tgt, tok=tok, valid=(age >= 0))


# ----------------------------------------------------------------------------- model
class ResBlock(nn.Module):
    def __init__(self, ch, dil, drop):
        super().__init__()
        self.dil = dil
        self.conv = nn.Conv1d(ch, 2 * ch, 2, dilation=dil)
        self.out = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.conv(F.pad(x, (self.dil, 0)))
        a, b = h.chunk(2, 1)
        h = torch.tanh(a) * torch.sigmoid(b)
        return x + self.drop(self.out(h))


class Net(nn.Module):
    def __init__(self, nc, L, ch=64, hid=384, drop=0.1, nlast=56):
        super().__init__()
        self.nlast = nlast
        self.inp = nn.Conv1d(nc, ch, 1)
        dils = [1, 2, 4, 8, 16, 32, 64]
        self.blocks = nn.ModuleList([ResBlock(ch, d, drop) for d in dils + dils[:4]])
        self.emb = nn.ModuleDict(dict(store=nn.Embedding(54, 12), fam=nn.Embedding(33, 12),
                                      cluster=nn.Embedding(17, 4), stype=nn.Embedding(5, 3),
                                      city=nn.Embedding(22, 4)))
        nemb = 12 + 12 + 4 + 3 + 4
        self.lastproj = nn.Sequential(nn.Linear(2 * nlast, 128), nn.GELU())
        ctx_in = 2 * ch + 128 + nemb + 8
        self.ctx = nn.Sequential(nn.Linear(ctx_in, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU())
        self.fut = nn.Sequential(nn.Conv1d(nc, 64, 3, padding=1), nn.GELU(), nn.Conv1d(64, 64, 3, padding=1), nn.GELU())
        self.hemb = nn.Embedding(H, 8)
        self.dec = nn.Sequential(nn.Linear(hid + 64 + 8 + nc, hid), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hid, hid // 2), nn.GELU(), nn.Linear(hid // 2, 1))

    def forward(self, b):
        xh = b["xh"].transpose(1, 2)                      # B C L
        z = self.inp(xh)
        for blk in self.blocks:
            z = blk(z)
        last = torch.cat([b["xh"][:, -self.nlast:, Panel.Y], b["xh"][:, -self.nlast:, Panel.PR]], 1)
        e = torch.cat([self.emb[k](b["cat"][k]) for k in self.emb], 1)
        ctx = self.ctx(torch.cat([z[:, :, -1], z.mean(2), self.lastproj(last), e, b["num"]], 1))
        fu = self.fut(b["xf"].transpose(1, 2)).transpose(1, 2)        # B H 64
        Bn = ctx.shape[0]
        hcode = self.hemb.weight[None].expand(Bn, -1, -1)
        dec_in = torch.cat([ctx[:, None].expand(-1, H, -1), fu, hcode, b["xf"]], 2)
        return self.dec(dec_in).squeeze(-1) + b["lvl"][:, None]


# ----------------------------------------------------------------------------- train / predict
def train_one(pn, seed, steps, L, bs, lr, tau, first_cut, eval_fn=None, eval_every=0, wd=1e-4, **mk):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(Panel.NC, L, **mk).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    cuts = np.arange(max(first_cut, L + 364), pn.fc)   # cutoffs with >=1 known target day
    cuts = cuts[~((cuts + H >= EQ0) & (cuts < EQ1))]  # targets fully in quake period are masked anyway
    p = np.ones(len(cuts)) if tau is None else np.exp((cuts - pn.fc) / tau)
    p /= p.sum()
    cuts_t = torch.from_numpy(cuts).to(DEV)
    p_t = torch.from_numpy(p).float().to(DEV)
    g = torch.Generator(device=DEV).manual_seed(seed)
    t0 = time.time()
    run = 0.0
    for it in range(steps):
        net.train()
        s = torch.randint(0, pn.S, (bs,), device=DEV, generator=g)
        c = cuts_t[torch.multinomial(p_t, bs, replacement=True, generator=g)]
        b = make_batch(pn, s, c, L)
        w = (b["tok"] & b["valid"][:, None]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(b)
        loss = (((out.float() - b["tgt"]) ** 2) * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if it else loss.item()
        if eval_fn is not None and eval_every and ((it + 1) % eval_every == 0 or it + 1 == steps):
            print(f"    step {it + 1} loss {run:.4f} eval {eval_fn(net):.5f}  {time.time() - t0:.0f}s", flush=True)
    return net


@torch.no_grad()
def predict(net, pn, L):
    net.eval()
    s = torch.arange(pn.S, device=DEV)
    c = torch.full_like(s, pn.fc)
    b = make_batch(pn, s, c, L)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(b).float()
    out = out.clamp(min=0)
    out[~b["valid"]] = 0
    return out.cpu().numpy()


def run(window, seeds=(0,), steps=12000, L=128, bs=2048, lr=2e-3, tau=None, first="2014-06-01",
        name="m9", p16="sel", eval_every=0, wd=1e-4, **mk):
    d = load()
    fc = di(WINDOWS[window])
    P = p16fix(d["P"], p16) if window == "test" and p16 else d["P"]
    pn = Panel(d, P, fc)
    truth = d["Y"][:, fc + 1:fc + 17]
    ok = ~np.isnan(truth)
    if window in EXCLUDE:
        ok &= ~d["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]

    def ev(net):
        M, _ = zero_rule(predict(net, pn, L), d["Y"], fc)
        return float(np.sqrt(np.mean((M[ok] - truth[ok]) ** 2)))

    acc = np.zeros((pn.S, H))
    for i, sd in enumerate(seeds):
        t1 = time.time()
        net = train_one(pn, sd, steps, L, bs, lr, tau, di(first),
                        eval_fn=ev if window != "test" else None, eval_every=eval_every, wd=wd, **mk)
        acc += predict(net, pn, L)
        msg = ""
        if window != "test":
            M, _ = zero_rule(acc / (i + 1), d["Y"], fc)
            msg = f" ens{i + 1} {np.sqrt(np.mean((M[ok] - truth[ok]) ** 2)):.5f}"
        print(f"  [{window}] seed {sd} {time.time() - t1:.0f}s{msg}", flush=True)
    M = (acc / len(seeds)).astype(np.float32)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)
    M, _ = zero_rule(M, d["Y"], fc)
    np.save(out / f"{window}.npy", M)
    if window != "test":
        sc = float(np.sqrt(np.mean((M[ok] - truth[ok]) ** 2)))
        print(f"[{window}] {name} RMSLE {sc:.5f}", flush=True)
        return sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--first", default="2014-06-01")
    ap.add_argument("--name", default="m9")
    ap.add_argument("--p16", default="sel")
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--hid", type=int, default=384)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()
    run(a.window, seeds=tuple(int(x) for x in a.seeds.split(",")), steps=a.steps, L=a.L, bs=a.bs, lr=a.lr,
        tau=a.tau, first=a.first, name=a.name, p16=a.p16, eval_every=a.eval_every,
        hid=a.hid, ch=a.ch, drop=a.drop, wd=a.wd)
