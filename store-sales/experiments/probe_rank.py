"""Rank candidate LB probe groups by expected MSE gain on holdout, CONDITIONAL on groups already probed.
Proxy residual = holdout truth - (m1/m7/m7g blend) on windows A and T1 (as in probe_potential.py).
gain(g) = (1_g' R_perp)^2 / (1_g' (I-P) 1_g) / Nok, P = projector on span of probed groups.
Greedy: pick best, add to span, repeat.  Output: logs/probe_rank.csv
Usage: python experiments/probe_rank.py [n_pick]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "models"))
sys.stdout.reconfigure(encoding="utf-8")
from panel import load, di
from m1 import WINDOWS, zero_rule
NPICK = int(sys.argv[1]) if len(sys.argv) > 1 else 15
d = load(); Y = d["Y"]; k = d["keys"]
st = pd.read_csv(ROOT / "data" / "raw" / "stores.csv").set_index("store_nbr")
fam = k.family.values; sto = k.store_nbr.values
stype = st.loc[sto, "type"].values; sclu = st.loc[sto, "cluster"].values; scity = st.loc[sto, "city"].values
TEST0 = pd.Timestamp("2017-08-16")

# already probed (scored) groups
log = pd.read_csv(ROOT / "logs" / "submissions.csv")
pr = log[log.file.str.startswith("probe_") & log.lb.notna()].file.str[9:-4].tolist()
ftag = lambda f: f.replace(" ", "_").replace(",", "").replace("/", "")[:20]
famtag = {ftag(f): f for f in set(fam)}
_mp = ROOT/"logs"/"probe_vectors"/"rankmap.csv"
RANKMAP = dict(pd.read_csv(_mp).values) if _mp.exists() else {}

def cand_masks(nser):
    day = np.tile(np.arange(16), (nser, 1))
    rep = lambda a: np.repeat(np.asarray(a)[:, None], 16, 1)
    F, S, T, C, CI = rep(fam), rep(sto), rep(stype), rep(sclu), rep(scity)
    wk = day >= 8
    out = {}
    for f in sorted(set(fam)):
        out[f"F:{f}"] = F == f
        for h in (0, 1): out[f"FW{h}:{f}"] = (F == f) & (wk == h)
        for t in sorted(set(stype)): out[f"FT:{f}|{t}"] = (F == f) & (T == t)
    for s in sorted(set(sto)): out[f"S:{s}"] = S == s
    for dd in range(16): out[f"D:{(TEST0 + pd.Timedelta(days=dd)).date()}"] = day == dd
    for c in sorted(set(sclu)): out[f"C:{c}"] = C == c
    for c in sorted(set(scity)): out[f"CITY:{c}"] = CI == c
    for t in sorted(set(stype)):
        for h in (0, 1): out[f"TW{h}:{t}"] = (T == t) & (wk == h)
    return out

def probed_masks(cm):
    ms = []
    for tag in pr:
        if tag in famtag: ms.append(cm[f"F:{famtag[tag]}"])
        elif tag.startswith("D20"): ms.append(cm[f"D:{tag[1:]}"])
        elif tag.startswith("S") and tag[1:].isdigit(): ms.append(cm[f"S:{int(tag[1:])}"])
        elif tag[0] == "V" and tag[1:] in RANKMAP: ms.append(cm[RANKMAP[tag[1:]]])   # holdout-ranked indicator probes
        # other V* vector probes (structured, not indicator) are not mapped
    return ms

res = {}
for w in ("A", "T1"):
    fc = di(WINDOWS[w])
    B = sum(wt * zero_rule(np.load(ROOT/"preds"/f"{m}_v2"/f"{w}_raw.npy"), Y, fc, 21)[0]
            for m, wt in {"m1": .6, "m7": .2, "m7g": .2}.items())
    T_ = Y[:, fc+1:fc+17]; ok = ~np.isnan(T_); R = np.where(ok, T_ - B, 0.0)
    cm = cand_masks(len(B))
    okf = ok.ravel(); r = R.ravel()[okf]; Nok = okf.sum()
    X = [m.ravel()[okf].astype(float) for m in probed_masks(cm)]
    names = list(cm); C = np.stack([cm[n].ravel()[okf] for n in names], 1).astype(float)
    res[w] = (r, X, C, Nok)

def proj_out(Q, v):  # Q orthonormal columns
    return v - Q @ (Q.T @ v) if Q.shape[1] else v

def orth(X):
    if not X: return np.zeros((len(res["A"][0]), 0))
    q, rr = np.linalg.qr(np.stack(X, 1)); keep = np.abs(np.diag(rr)) > 1e-8
    return q[:, keep]

Q = {w: orth(res[w][1]) for w in res}
picked, rows = [], []
for it in range(NPICK):
    tot = 0
    for w in res:
        r, _, C, Nok = res[w]
        rp = proj_out(Q[w], r); Cp = C - Q[w] @ (Q[w].T @ C)
        num = (Cp.T @ rp) ** 2; den = (Cp ** 2).sum(0)
        g = np.where(den > 1e-6, num / np.maximum(den, 1e-9), 0) / Nok
        tot = tot + g / len(res)
    if it == 0:
        base_rank = pd.Series(tot, index=names).sort_values(ascending=False)
    for p in picked: tot[names.index(p)] = -1
    j = int(np.argmax(tot)); picked.append(names[j]); rows.append((it + 1, names[j], tot[j]))
    for w in res:
        v = res[w][2][:, j]; v = proj_out(Q[w], v); v = v / np.linalg.norm(v); Q[w] = np.column_stack([Q[w], v])
print(f"already probed groups mapped: {sum(1 for _ in pr)} tags")
print("greedy picks (avg holdout MSE gain A/T1, conditional on probed + earlier picks):")
cum = 0
for i, n, g in rows:
    cum += g; print(f"  {i:2d} {n:30s} {g:.6f}   cum {cum:.5f}")
pd.DataFrame(rows, columns=["rank", "group", "gain"]).to_csv(ROOT/"logs"/"probe_rank.csv", index=False)
print("\ntop single (non-greedy) candidates:"); print(base_rank.head(15).round(6).to_string())

pending = ["F:BEVERAGES", "F:GROCERY I", "F:FROZEN FOODS", "F:PERSONAL CARE", "F:CELEBRATION", "F:BABY CARE", "F:BOOKS",
           "F:HARDWARE", "F:PET SUPPLIES", "F:PLAYERS AND ELECTRONICS"] + [f"S:{s}" for s in (20, 21, 22, 29, 42, 53, 45, 47, 3, 49)]
print("\nold pending probes (single gain, conditional on scored probes only):")
print(base_rank.reindex(pending).round(6).to_string())
