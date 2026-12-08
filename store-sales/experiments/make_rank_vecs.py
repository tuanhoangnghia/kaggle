"""Write 0/1 indicator vectors (test order of load_test) for groups ranked by probe_rank.py -> logs/probe_vectors/<tag>.npy
and print the tag list for `probe_groups.py vec`.  Usage: python experiments/make_rank_vecs.py <n_top>"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from blend import load_test
n = int(sys.argv[1])
t = load_test(); st = pd.read_csv(ROOT/"data"/"raw"/"stores.csv").set_index("store_nbr")
fam = t.family.values; sto = t.store_nbr.values; typ = st.loc[sto, "type"].values
clu = st.loc[sto, "cluster"].values; city = st.loc[sto, "city"].values
wk = (t.date >= pd.Timestamp("2017-08-24")).values.astype(int); day = t.date.dt.strftime("%Y-%m-%d").values
short = lambda s: re.sub(r"[^A-Za-z0-9]", "", s.title())[:14]
tags = []
for g in pd.read_csv(ROOT/"logs"/"probe_rank.csv").group.head(n):
    kind, val = g.split(":", 1)
    if kind == "FT": f, ty = val.split("|"); m = (fam == f) & (typ == ty); tag = f"ft{short(f)}{ty}"
    elif kind.startswith("FW"): h = int(kind[2]); m = (fam == val) & (wk == h); tag = f"fw{h}{short(val)}"
    elif kind.startswith("TW"): h = int(kind[2]); m = (typ == val) & (wk == h); tag = f"tw{h}type{val}"
    elif kind == "CITY": m = city == val; tag = f"city{short(val)}"
    elif kind == "C": m = clu == int(val); tag = f"clu{val}"
    elif kind == "S": m = sto == int(val); tag = f"sto{val}"
    elif kind == "F": m = fam == val; tag = f"fam{short(val)}"
    elif kind == "D": m = day == val; tag = f"day{val.replace('-', '')}"
    assert m.sum() > 0, g
    np.save(ROOT/"logs"/"probe_vectors"/f"{tag}.npy", m.astype(float)); tags.append(tag)
    print(f"{g:35s} -> V{tag}  cells {int(m.sum())}")
mp = ROOT/"logs"/"probe_vectors"/"rankmap.csv"
old = pd.read_csv(mp) if mp.exists() else pd.DataFrame(columns=["tag", "group"])
new = pd.DataFrame({"tag": tags, "group": list(pd.read_csv(ROOT/"logs"/"probe_rank.csv").group.head(n))})
pd.concat([old, new]).drop_duplicates("tag", keep="last").to_csv(mp, index=False)   # V-tag -> group, read by probe_rank.py
print(" ".join(tags))
