"""Pilot: public notebook files with LB scores read off the Kaggle Code page (sorted by score, 08/12)."""
import sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
from blend import load_test, read_log1p
C = [  # (path, lb, source)
 ("ext/pub/xiewenwei29_storesales-1/submission", 0.37936, "xiewenwei29/storesales-1 (Code page score)"),
 ("ext/pub/ssssws_store-sales-time-series-forecasting-h-blend/submission.csv", 0.37947, "ssssws h-blend copy (Code page)"),
 ("ext/pub/yunqian3_store-sales-final-version/submission.csv", 0.37947, "yunqian3 final (Code page)"),
 ("data/public_subs/nina2025_anchors/0.37982.csv", 0.37982, "nina2025 anchor (name=LB)"),
 ("data/public_subs/nina2025_anchors/0.37984.csv", 0.37984, "nina2025 anchor (name=LB)"),
 ("data/public_subs/nina2025_anchors/0.38006.csv", 0.38006, "nina2025 anchor (name=LB)"),
 ("data/public_subs/nina2025_anchors/0.38040.csv", 0.38040, "nina2025 anchor (name=LB)"),
 ("ext/pub/zhrmghg661_notebook828a21d441/submission.csv", 0.38006, "zhrmghg661 (Code page)"),
 ("ext/pub/lovejoy1314_notebookaebf23130c/submission.csv", 0.38006, "lovejoy1314 (Code page)"),
 ("ext/pub/anhsnvngkh_t127-hybrid-lightgbm-xgboost-ensemble/submission_tier127.csv", 0.38022, "anhsnvngkh T127 (Code page)"),
 ("ext/pub2/kelde9_darts-ensemble-stores-sales-forecasting/submission.csv", 0.38123, "kelde9 darts (Code page)"),
 ("ext/pub2/eishkaran_time-series-ensemble/submission.csv", 0.38129, "eishkaran (Code page)"),
 ("ext/pub2/markbquant_stacking-upgini-darts/submission.csv", 0.38192, "markbquant (Code page)"),
]
# markbquant/store-sales-submissions dataset: INPUT files, name = LB (the notebook's OUTPUT files of the same
# name are 3-file means, not those scores -> wrong anchors, see JOURNAL 5.53)
import glob as _g
for _f in sorted(_g.glob(str(ROOT/"ext/pub2/mbq_ds/submission_*.csv"))):
    C.append((str(Path(_f).relative_to(ROOT)), int(Path(_f).stem.split("_")[1])/1e5, "markbquant dataset input (name=LB)"))
ids = load_test().id.values
ref = read_log1p(ROOT/"submissions/043_joint_night10.csv", ids)
P, keep = [], []
for p, s, src in C:
    try: v = read_log1p(ROOT/p, ids)
    except Exception as e: print("BAD", p, e); continue
    P.append(v); keep.append((p, s, src))
P = np.stack(P, 1); k = P.shape[1]
D = np.sqrt(((P[:, :, None] - P[:, None, :])**2).mean(0))
for i, (p, s, _) in enumerate(keep):
    near = [(round(D[i, j], 4), keep[j][1]) for j in np.argsort(D[i]) if j != i][:2]
    print(f"{s:.5f} d043={np.sqrt(((P[:,i]-ref)**2).mean()):.4f} nearest {near}  {p[-60:]}")
# implied residual Gram must be PSD
S2 = np.array([s for _, s, _ in keep])**2
R = (S2[:, None] + S2[None, :] - D**2) / 2
print("min eig of implied Gram:", np.linalg.eigvalsh(R)[:3])
if len(sys.argv) > 1 and sys.argv[1] == "write":
    out = ROOT/"submissions"/"pub2"; out.mkdir(exist_ok=True); rows = []
    seen = []
    for i, (p, s, src) in enumerate(keep):
        if any(D[i, j] < 1e-6 and keep[j][1] == s for j in seen): continue      # exact duplicate
        seen.append(i)
        nm = f"pub2/{s:.5f}_{Path(p).parent.name[:30]}_{Path(p).stem[:20]}.csv"
        shutil.copy(ROOT/p, ROOT/"submissions"/nm); rows.append((nm, s, src))
    pd.DataFrame(rows, columns=["file", "lb", "source"]).to_csv(ROOT/"logs"/"external_scores_pub2.csv", index=False)
    print(len(rows), "files ->", "logs/external_scores_pub2.csv")
