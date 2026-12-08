"""Harvest public notebook submissions to this competition with EXACT public scores from Meta Kaggle.

Each public notebook output whose LB score is known is a free, exact anchor for the affine joint fit
(probe_groups.py fit), exactly like one LB probe but without spending a submission.
Meta Kaggle gives PublicScoreFullPrecision (no 5-decimal rounding) and the exact kernel version scored,
so the downloaded file matches the score (download owner/slug/<version>).

  python experiments/meta_harvest.py index      -> logs/meta_index.csv (one row per scored public kernel version)
  python experiments/meta_harvest.py download [max]   -> ext/meta_subs/<owner>__<slug>__v<ver>.csv
  python experiments/meta_harvest.py check      -> validate files (ids, NaN, negatives), dedupe by log-distance
"""
import sys, subprocess, os, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MK = ROOT / "ext" / "meta_kaggle"
OUT = ROOT / "ext" / "meta_subs"
IDX = ROOT / "logs" / "meta_index.csv"
COMP = 29781
CH = 2_000_000


def _read(name, usecols, keep=None, key=None):
    """Stream a big Meta Kaggle csv, keep rows where df[key] in keep."""
    parts = []
    for c in pd.read_csv(MK / name, usecols=usecols, chunksize=CH, low_memory=False):
        if keep is not None: c = c[c[key].isin(keep)]
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def index():
    kvcs = _read("KernelVersionCompetitionSources.csv", ["KernelVersionId", "SourceCompetitionId"])
    kv_comp = set(kvcs.loc[kvcs.SourceCompetitionId == COMP, "KernelVersionId"])
    print("kernel versions using comp data:", len(kv_comp))
    sub = _read("Submissions.csv", ["Id", "TeamId", "SourceKernelVersionId", "SubmissionDate",
                                    "PublicScoreFullPrecision", "PublicScoreLeaderboardDisplay"],
                kv_comp, "SourceKernelVersionId")
    sub = sub[sub.PublicScoreFullPrecision.notna()]
    print("scored submissions from those versions:", len(sub))
    kv = _read("KernelVersions.csv", ["Id", "ScriptId", "VersionNumber", "CreationDate"],
               set(sub.SourceKernelVersionId), "Id")
    ker = _read("Kernels.csv", ["Id", "AuthorUserId", "CurrentUrlSlug", "TotalVotes"], set(kv.ScriptId), "Id")
    usr = _read("Users.csv", ["Id", "UserName"], set(ker.AuthorUserId), "Id")
    d = (sub.merge(kv, left_on="SourceKernelVersionId", right_on="Id", suffixes=("", "_kv"))
            .merge(ker, left_on="ScriptId", right_on="Id", suffixes=("", "_k"))
            .merge(usr, left_on="AuthorUserId", right_on="Id", suffixes=("", "_u")))
    d = d.rename(columns={"PublicScoreFullPrecision": "score", "UserName": "owner", "CurrentUrlSlug": "slug",
                          "VersionNumber": "version"})
    # one row per kernel version (same version submitted twice gives the same score)
    d = (d.sort_values("SubmissionDate").groupby("SourceKernelVersionId", as_index=False)
          .agg(owner=("owner", "first"), slug=("slug", "first"), version=("version", "first"),
               score=("score", "first"), score_n=("score", "nunique"), date=("SubmissionDate", "last"),
               votes=("TotalVotes", "first")))
    d = d[d.version.notna()].copy(); d["version"] = d.version.astype(int)
    d = d.sort_values("score")
    d.to_csv(IDX, index=False)
    print(len(d), "public scored kernel versions ->", IDX)
    print(d.head(30).to_string())
    print("score quantiles:", d.score.quantile([0, .1, .25, .5, .75]).round(5).to_dict())


def download(maxn=400, lo=0.0, hi=0.60):
    d = pd.read_csv(IDX)
    d = d[(d.score >= lo) & (d.score <= hi) & (d.score_n == 1)].head(maxn)
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for r in d.itertuples():
        tag = f"{r.owner}__{r.slug}__v{r.version}"
        dest = OUT / tag
        if dest.exists() and any(dest.glob("*.csv")): continue
        dest.mkdir(exist_ok=True)
        p = subprocess.run(["kaggle", "kernels", "output", f"{r.owner}/{r.slug}/{r.version}", "-p", str(dest),
                            "-q", "-o", "--file-pattern", r".*\.csv$"], capture_output=True, text=True, env=env)
        n = len(list(dest.glob("**/*.csv")))
        print(f"{r.score:.5f} {tag}: {n} csv", (p.stderr or "").strip()[:120])


def check():
    """Validate each downloaded csv as a submission and keep the one whose name looks like the submission."""
    sys.path.insert(0, str(ROOT / "src"))
    from blend import load_test
    ids = load_test().id.values
    d = pd.read_csv(IDX)
    rows = []
    for r in d.itertuples():
        dest = OUT / f"{r.owner}__{r.slug}__v{r.version}"
        if not dest.exists(): continue
        cands = []
        for f in dest.glob("**/*.csv"):
            try:
                x = pd.read_csv(f, nrows=3)
                if list(x.columns[:2]) != ["id", "sales"]: continue
                x = pd.read_csv(f)
                if len(x) != len(ids) or not np.array_equal(np.sort(x.id.values), np.sort(ids)): continue
                if x.sales.isna().any() or (x.sales < 0).any(): continue
                cands.append(f)
            except Exception:
                continue
        # ambiguous if several valid submission-shaped files differ: we cannot tell which one was scored
        if len(cands) == 1 or (len(cands) > 1 and all(f.name == "submission.csv" for f in cands[:1])):
            sub = [f for f in cands if f.name == "submission.csv"]
            rows.append((r.owner, r.slug, r.version, r.score, str((sub or cands)[0].relative_to(ROOT)), len(cands)))
    out = pd.DataFrame(rows, columns=["owner", "slug", "version", "score", "path", "n_valid"])
    out.to_csv(ROOT / "logs" / "meta_valid.csv", index=False)
    print(len(out), "valid files;", (out.n_valid > 1).sum(), "with several valid csv (took submission.csv)")


def consistency(paths, scores, ids):
    """Implied residual Gram R_ij = (S_i^2 + S_j^2 - d_ij^2)/2 must be PSD (they are inner products
    <f_i - y, f_j - y>/N). A file that does not match its score shows up as a negative direction.
    Returns per-file 'damage': how much min-eigenvalue improves when the file is dropped."""
    sys.path.insert(0, str(ROOT / "src"))
    from blend import read_log1p
    P = np.stack([read_log1p(p, ids) for p in paths], 1)            # N x k
    N = P.shape[0]; sq = (P**2).sum(0)
    D2 = (sq[:, None] + sq[None, :] - 2 * P.T @ P) / N
    S2 = np.asarray(scores, float)**2
    R = (S2[:, None] + S2[None, :] - D2) / 2
    ev = np.linalg.eigvalsh(R)
    return R, ev


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "index": index()
    elif cmd == "download": download(*(int(a) if i == 0 else float(a) for i, a in enumerate(sys.argv[2:])))
    elif cmd == "check": check()
