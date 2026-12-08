"""Build anchors from notebooks listed on the Kaggle Code page (sorted by score, 08/12), downloaded to ext/pub3/.

Rules (JOURNAL 5.53 lessons):
  * a notebook is usable only if its valid submission-shaped csv outputs are all identical (else we cannot
    tell which file the score belongs to);
  * the Code page score may belong to another version of the notebook -> screen each file by the implied
    residual Gram R_ij = (S_i^2 + S_j^2 - d_ij^2)/2 over the already-verified anchors: it must stay PSD.
    Rounding of 5-decimal scores alone moves eigenvalues by ~1e-6; flag below -TOL.
  * exact duplicates of an existing anchor (d < 1e-6) are skipped.
  python experiments/pub3_build.py            -> report
  python experiments/pub3_build.py write      -> submissions/pub3/*.csv + logs/external_scores_pub3.csv
"""
import sys, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from blend import load_test, read_log1p
sys.stdout.reconfigure(encoding="utf-8")
TOL = 3e-6

ids = load_test().id.values; N = len(ids); idset = set(ids)
page = pd.read_csv(ROOT / "logs" / "code_page_scores.csv")


def valid_csvs(d):
    out = []
    for f in sorted(d.glob("**/*.csv")):
        try:
            h = pd.read_csv(f, nrows=2)
            if [c.lower() for c in h.columns[:2]] != ["id", "sales"] or len(h.columns) != 2: continue
            x = pd.read_csv(f); x.columns = ["id", "sales"]
            if len(x) != N or set(x.id.values) != idset or x.sales.isna().any() or (x.sales <= -1).any(): continue
            out.append((f, x.set_index("id").sales.reindex(ids).values))
        except Exception:
            continue
    return out


# verified anchors already in the fit (own scored files + external + pub2)
log = pd.read_csv(ROOT / "logs" / "submissions.csv")
log = log[log.lb.notna() & ~log.file.str.startswith("probe_")][["file", "lb"]]
base = pd.concat([log] + [pd.read_csv(p)[["file", "lb"]] for p in
                          [ROOT/"logs/external_scores.csv", ROOT/"logs/external_scores_pub2.csv"]])
BP = np.stack([read_log1p(ROOT / "submissions" / f, ids) for f in base.file], 1)
BS2 = base.lb.values.astype(float) ** 2


def gram(P, S2):
    sq = (P ** 2).sum(0); D2 = (sq[:, None] + sq[None, :] - 2 * P.T @ P) / N
    return (S2[:, None] + S2[None, :] - D2) / 2


ev0 = np.linalg.eigvalsh(gram(BP, BS2))[0]
QMAX = 0.06
_best = log.loc[log.lb.astype(float).idxmin()]                 # best exactly scored own file (e.g. 044)
REF = read_log1p(ROOT / "submissions" / _best.file, ids); SREF = float(_best.lb)
print("plausibility reference:", _best.file, SREF)
print(f"base anchors {len(base)}, min eig {ev0:.2e}")

rows = []
for r in page.itertuples():
    d = ROOT / "ext" / "pub3" / r.ref.replace("/", "_")
    if not d.exists(): rows.append((r.ref, r.score, "not downloaded", None, None, None)); continue
    v = valid_csvs(d)
    if not v: rows.append((r.ref, r.score, "no valid csv", None, None, None)); continue
    arrs = [a for _, a in v]
    if any(np.abs(np.log1p(a) - np.log1p(arrs[0])).max() > 1e-9 for a in arrs[1:]):
        rows.append((r.ref, r.score, f"ambiguous {len(v)} csv", None, None, None)); continue
    p = np.log1p(arrs[0])
    dmin = np.sqrt(((BP - p[:, None]) ** 2).mean(0)).min()
    if dmin < 1e-6:
        rows.append((r.ref, r.score, "duplicate of anchor", dmin, None, str(v[0][0]))); continue
    ev = np.linalg.eigvalsh(gram(np.column_stack([BP, p]), np.append(BS2, r.score ** 2)))[0]
    # plausibility vs the best exactly-scored file: q = <f-ref, ref-y>/d^2 = (S^2 - Sref^2 - d^2)/(2 d^2).
    # Verified anchors all have q in [+0.004, +0.033]; own models p10..p90 = -0.053..+0.043 (JOURNAL 5.50, 5.54).
    # A file whose claimed score needs |q| > QMAX almost surely belongs to another notebook version.
    d2 = np.mean((p - REF) ** 2); q = (r.score ** 2 - SREF ** 2 - d2) / (2 * d2)
    st = "INCONSISTENT" if ev < ev0 - TOL else ("IMPLAUSIBLE q%+.3f" % q if abs(q) > QMAX else "ok")
    rows.append((r.ref, r.score, st, dmin, ev, str(v[0][0])))
rep = pd.DataFrame(rows, columns=["ref", "score", "status", "dmin", "mineig", "path"])
print(rep.status.value_counts().to_string())
print(rep[rep.status.isin(["ok", "INCONSISTENT"])].sort_values("mineig").head(15)
      [["ref", "score", "status", "dmin", "mineig"]].to_string())
rep.to_csv(ROOT / "logs" / "pub3_report.csv", index=False)

if len(sys.argv) > 1 and sys.argv[1] == "write":
    ok = rep[rep.status == "ok"].copy()
    # drop exact duplicates among themselves (same content and same score)
    out = ROOT / "submissions" / "pub3"; out.mkdir(exist_ok=True)
    for f in out.glob("*.csv"): f.unlink()
    ok["h"] = [hashlib.md5(np.round(np.log1p(pd.read_csv(p).set_index(pd.read_csv(p).columns[0]).iloc[:, 0]
                                                .reindex(ids).values), 9).tobytes()).hexdigest() for p in ok.path]
    bad = {h for h, g in ok.groupby("h") if g.score.nunique() > 1}       # same file, two scores -> one is wrong
    for h in bad: print("same file, different scores -> dropped:", ok[ok.h == h][["ref", "score"]].values.tolist())
    recs = []
    for h, g in ok[~ok.h.isin(bad)].groupby("h", sort=False):
        r = g.iloc[0]
        nm = f"pub3/{r.score:.5f}_{r.ref.replace('/', '__')[:60]}.csv"
        shutil.copy(r.path, ROOT / "submissions" / nm); recs.append((nm, r.score, f"Code page 08/12: {r.ref}"))
    pd.DataFrame(recs, columns=["file", "lb", "source"]).to_csv(ROOT / "logs" / "external_scores_pub3.csv", index=False)
    print(len(recs), "anchors -> logs/external_scores_pub3.csv")
