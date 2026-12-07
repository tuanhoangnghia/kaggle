"""M10 - deep learning model: store-joint neural network on the M1 feature set.

One sample = (store, cutoff c, horizon h) with all 33 families at once (33 x F feature matrix).
The network sees store-wide signals (all families' recent levels / promotions together), learned
store / family / series embeddings, a shared per-family MLP with residual blocks, a linear skip and a
family-specific readout. Output = mean_28 level + learned correction (log1p space).
Optional hurdle head: E[log1p] = P(sale > 0) * positive-level.

Idea credit: store-joint structure inspired by the public notebook
rouaanaim/store-sales-neural-demand-forecasts; implementation and features are our own (M1 features).

Usage: .venv/bin/python -I src/models/m10.py <window> [--seeds 0,1,2] [--steps N] [--step 7] ...
Writes preds/<name>/<window>.npy (1782 x 16 log1p, zero rule applied).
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
from features import CAT_COLS, FeatureBuilder, make_train  # noqa: E402
from panel import di, load, p16fix  # noqa: E402

WINDOWS = {"A": "2017-07-30", "B": "2016-08-15", "T1": "2017-07-25", "T2": "2017-06-27", "B15": "2015-08-15",
           "test": "2017-08-15"}
EXCLUDE = {"B": [18, 25]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NST, NFAM, H = 54, 33, 16
STOREWIDE = ["mean_7", "mean_28", "promo_t", "dow4_m28", "promo_rel"]


def zero_rule(pred, Y, c, days=21):
    dead = np.nansum(np.nan_to_num(Y[:, c - days + 1:c + 1]), axis=1) == 0
    pred = pred.copy()
    pred[dead] = 0
    return pred, dead


def to_tensor(df, feats, mu=None, sd=None):
    """Long rows -> (G*54, 33, F) normalised features, raw level, target, masks, ids."""
    s = df._s.values.astype(np.int64)
    store = s // NFAM
    fam = s % NFAM
    assert (store == df.store_nbr.values.astype(np.int64) - 1).all()
    c = df._t.values.astype(np.int64) - df.h.values.astype(np.int64)
    key = c * 32 + df.h.values.astype(np.int64)
    uk, gi = np.unique(key, return_inverse=True)
    n = len(uk) * NST
    row = gi * NST + store
    Xr = df[feats].to_numpy(np.float32)
    if mu is None:
        mu = np.nanmean(Xr, 0)
        sd = np.nanstd(Xr, 0) + 1e-3
    Z = np.nan_to_num((Xr - mu) / sd).astype(np.float32)
    X = np.zeros((n, NFAM, len(feats)), np.float32)
    X[row, fam] = Z
    lvl = np.zeros((n, NFAM), np.float32)
    lvl[row, fam] = np.nan_to_num(df.mean_28.values)
    y = np.zeros((n, NFAM), np.float32)
    yv = df._y.values
    y[row, fam] = np.nan_to_num(yv)
    ok = np.zeros((n, NFAM), bool)
    ok[row, fam] = ~np.isnan(yv)
    present = np.zeros((n, NFAM), bool)
    present[row, fam] = True
    tt = np.zeros(n, np.int64)
    tt[row] = df._t.values
    out = dict(X=X, lvl=lvl, y=y, ok=ok, present=present, store=np.arange(n) % NST, t=tt,
               h=(uk % 32)[np.arange(n) // NST])
    return out, mu, sd, (row, fam)


class Block(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, x):
        return x + self.f(x)


class StoreJointNet(nn.Module):
    def __init__(self, nf, sw_idx, d=64, drop=0.05, nblocks=2, hurdle=False):
        super().__init__()
        self.sw_idx = sw_idx
        self.hurdle = hurdle
        self.fam = nn.Embedding(NFAM, 12)
        self.series = nn.Embedding(NST * NFAM, 6)
        self.store = nn.Embedding(NST, 12)
        self.hemb = nn.Embedding(H + 1, 4)
        self.local = nn.Sequential(nn.Linear(nf + 18, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.sw = nn.Sequential(nn.Linear(NFAM * len(sw_idx), 64), nn.SiLU())
        self.ctx = nn.Sequential(nn.Linear(64 + 12 + 4, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, drop) for _ in range(nblocks)])
        nout = 2 if hurdle else 1
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, nout))
        self.readout = nn.Parameter(torch.zeros(NFAM, nout, d))
        self.skip = nn.Linear(nf, nout)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        self.register_buffer("fid", torch.arange(NFAM))

    def forward(self, X, store, h, lvl):
        B = X.shape[0]
        fe = self.fam(self.fid).expand(B, -1, -1)
        se = self.series(store[:, None] * NFAM + self.fid)
        loc = self.local(torch.cat([X, fe, se], -1))
        sw = self.sw(X[:, :, self.sw_idx].flatten(1))
        ctx = self.ctx(torch.cat([sw, self.store(store), self.hemb(h)], 1))
        z = loc + ctx[:, None]
        for b in self.blocks:
            z = b(z)
        o = self.skip(X) + self.head(z) + torch.einsum("bfd,fkd->bfk", z, self.readout)
        if not self.hurdle:
            return lvl + o[..., 0], None
        pos = F.softplus(o[..., 1] + lvl.clamp(min=0.05).expm1().log())  # positive-sales level
        logit = o[..., 0] + 2.0
        return torch.sigmoid(logit) * pos, (logit, pos)


def run(window, seeds=(0,), steps=6000, bs=256, lr=2e-3, wd=5e-3, step=7, first="2015-01-01",
        tau=None, d=64, drop=0.05, nblocks=2, hurdle=False, name="m10", p16="sel", eval_every=0, extra=False):
    dd = load()
    fc = di(WINDOWS[window])
    P = p16fix(dd["P"], p16) if window == "test" and p16 else dd["P"]
    fb = FeatureBuilder(dd, P=P, extra=extra)
    t0 = time.time()
    tr = make_train(fb, fc, first_date=first, step=step)
    te = fb.build(fc)
    feats = [c for c in tr.columns if not c.startswith("_") and c not in CAT_COLS]
    sw_idx = [feats.index(c) for c in STOREWIDE]
    TR, mu, sd, _ = to_tensor(tr, feats)
    TE, _, _, (row_te, fam_te) = to_tensor(te, feats, mu, sd)
    del tr
    print(f"[{window}] train store-samples {len(TR['X']):,} feats {len(feats)} build {time.time() - t0:.0f}s", flush=True)
    g = {k: torch.from_numpy(v).to(DEV) for k, v in TR.items()}
    gt = {k: torch.from_numpy(v).to(DEV) for k, v in TE.items()}
    n = len(TR["X"])
    w = np.ones(n) if tau is None else np.exp((TR["t"] - fc) / tau)
    w_t = torch.from_numpy(w / w.sum()).float().to(DEV)

    truth = dd["Y"][:, fc + 1:fc + 17]
    okm = ~np.isnan(truth)
    if window in EXCLUDE:
        okm &= ~dd["keys"].store_nbr.isin(EXCLUDE[window]).values[:, None]
    s_te = te._s.values
    h_te = te.h.values.astype(int)

    def predict(net):
        net.eval()
        with torch.no_grad():
            out, _ = net(gt["X"], gt["store"], gt["h"], gt["lvl"])
        net.train()
        o = out.clamp(min=0).cpu().numpy()
        M = np.zeros((dd["Y"].shape[0], H), np.float32)
        M[s_te, h_te - 1] = o[row_te, fam_te]
        return M

    def score(M):
        Mz, _ = zero_rule(M, dd["Y"], fc)
        return float(np.sqrt(np.mean((Mz[okm] - truth[okm]) ** 2)))

    acc = np.zeros((dd["Y"].shape[0], H))
    for i, sdd in enumerate(seeds):
        torch.manual_seed(sdd)
        gen = torch.Generator(device=DEV).manual_seed(sdd)
        net = StoreJointNet(len(feats), sw_idx, d=d, drop=drop, nblocks=nblocks, hurdle=hurdle).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
        t1 = time.time()
        for it in range(steps):
            idx = torch.multinomial(w_t, bs, replacement=True, generator=gen)
            y, okb = g["y"][idx], g["ok"][idx].float()
            out, aux = net(g["X"][idx], g["store"][idx], g["h"][idx], g["lvl"][idx])
            loss = (((out - y) ** 2) * okb).sum() / okb.sum().clamp(min=1)
            if hurdle:
                logit, pos = aux
                inc = (y > 0).float()
                loss = loss + 0.2 * (F.binary_cross_entropy_with_logits(logit, inc, reduction="none") * okb).sum() / okb.sum() \
                    + 0.1 * (((pos - y) ** 2) * inc * okb).sum() / (inc * okb).sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sch.step()
            if window != "test" and eval_every and (it + 1) % eval_every == 0:
                print(f"    step {it + 1} eval {score(predict(net)):.5f} {time.time() - t1:.0f}s", flush=True)
        acc += predict(net)
        msg = f" ens{i + 1} {score(acc / (i + 1)):.5f}" if window != "test" else ""
        print(f"  [{window}] seed {sdd} {time.time() - t1:.0f}s{msg}", flush=True)
    M = (acc / len(seeds)).astype(np.float32)
    out = ROOT / "preds" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{window}_raw.npy", M)
    Mz, _ = zero_rule(M, dd["Y"], fc)
    np.save(out / f"{window}.npy", Mz)
    if window != "test":
        sc = score(M)
        print(f"[{window}] {name} RMSLE {sc:.5f}", flush=True)
        return sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-3)
    ap.add_argument("--step", type=int, default=7)
    ap.add_argument("--first", default="2015-01-01")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--nblocks", type=int, default=2)
    ap.add_argument("--hurdle", action="store_true")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--name", default="m10")
    ap.add_argument("--p16", default="sel")
    ap.add_argument("--eval_every", type=int, default=0)
    a = ap.parse_args()
    run(a.window, seeds=tuple(int(x) for x in a.seeds.split(",")), steps=a.steps, bs=a.bs, lr=a.lr, wd=a.wd,
        step=a.step, first=a.first, tau=a.tau, d=a.d, drop=a.drop, nblocks=a.nblocks, hurdle=a.hurdle,
        name=a.name, p16=a.p16, eval_every=a.eval_every, extra=a.extra)
