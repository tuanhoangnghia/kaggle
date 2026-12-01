"""Quick fact-finding for PLAN.md. Run: .venv/Scripts/python -I experiments/eda_facts.py"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SUBS = ROOT / "data" / "public_subs"
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

train = pd.read_csv(RAW / "train.csv", parse_dates=["date"])
test = pd.read_csv(RAW / "test.csv", parse_dates=["date"])
stores = pd.read_csv(RAW / "stores.csv")
hol = pd.read_csv(RAW / "holidays_events.csv", parse_dates=["date"])

print("== shapes", train.shape, test.shape)
print("train dates", train.date.min().date(), train.date.max().date(), "n", train.date.nunique())
print("test dates", test.date.min().date(), test.date.max().date(), "n", test.date.nunique())
alld = pd.date_range(train.date.min(), train.date.max())
print("missing train dates", [d.date().isoformat() for d in alld.difference(train.date.unique())])
print("series", train.groupby(["store_nbr", "family"]).ngroups)

# ---- panel
dates = pd.date_range(train.date.min(), test.date.max())
S = train.pivot(index=["store_nbr", "family"], columns="date", values="sales").reindex(columns=dates)
P = (pd.concat([train, test]).pivot(index=["store_nbr", "family"], columns="date", values="onpromotion")
     .reindex(index=S.index, columns=dates).fillna(0))
Y = np.log1p(S)
keys = S.index.to_frame(index=False)
cut = pd.Timestamp("2017-08-15")

# ---- promotions around the test window
print("\n== promo items per day (all stores)")
pr = P.sum(axis=0)
print(pr["2017-07-26":"2017-08-31"].astype(int).to_string())
wed = pr[pr.index.dayofweek == 2]
print("Aug16 / mean(Aug2, Aug9, Aug23):",
      round(wed["2017-08-16"] / wed[["2017-08-02", "2017-08-09", "2017-08-23"]].mean(), 3))
pf = P.groupby(level="family").sum()
r = pd.DataFrame({"aug09": pf[pd.Timestamp("2017-08-09")], "aug16": pf[pd.Timestamp("2017-08-16")],
                  "aug23": pf[pd.Timestamp("2017-08-23")]})
r["ratio16_vs_23"] = (r.aug16 / r.aug23.replace(0, np.nan)).round(2)
print(r.sort_values("aug16", ascending=False).head(15).to_string())
# series whose Aug16 promo exceeds their max over the previous 56 days
hist_max = P.loc[:, cut - pd.Timedelta(days=55):cut].max(axis=1)
print("series with Aug16 promo > max of last 56 train days:", int((P[pd.Timestamp('2017-08-16')] > hist_max).sum()),
      "| same for Aug23:", int((P[pd.Timestamp('2017-08-23')] > hist_max).sum()))

# ---- dead / sparse series at the cutoff
print("\n== zero-sales series at cutoff 2017-08-15")
for days in (14, 21, 28, 56, 112, 365, 10000):
    w = S.loc[:, max(dates[0], cut - pd.Timedelta(days=days - 1)):cut]
    print(f"no sales in last {days:>5} days: {(w.sum(axis=1) == 0).sum():4d} series")
z21 = S.loc[:, cut - pd.Timedelta(days=20):cut].sum(axis=1) == 0
z365 = S.loc[:, cut - pd.Timedelta(days=364):cut].sum(axis=1) == 0
print("zero-21 but not zero-365, by family:")
print(keys[(z21 & ~z365).values].family.value_counts().to_string())
print("stores fully dead in last 21 days:", sorted(set(keys.store_nbr) - set(keys[~z21.values].store_nbr)))

# historical check of the zero rule: for past cutoffs, how often does a zero-N series sell in the next 16 days
print("\n== zero rule backtest: share of zero-N series that sell again within 16 days, and mean log1p when they do")
for c in ["2016-08-15", "2017-03-20", "2017-05-15", "2017-06-12", "2017-07-10", "2017-07-30"]:
    c = pd.Timestamp(c)
    fut = Y.loc[:, c + pd.Timedelta(days=1):c + pd.Timedelta(days=16)]
    row = [c.date().isoformat()]
    for days in (21, 56, 365):
        z = S.loc[:, c - pd.Timedelta(days=days - 1):c].sum(axis=1) == 0
        f = fut[z.values]
        row.append(f"N={days}: n={int(z.sum())} wake={(f.sum(axis=1) > 0).mean():.3f} mse_if_zero={np.nanmean(f.values ** 2):.4f}")
    print(" | ".join(row))

# ---- holidays in/near the test window
print("\n== holidays 2017-08-01..2017-08-31")
print(hol[(hol.date >= "2017-08-01") & (hol.date <= "2017-08-31")].to_string(index=False))
print("same window 2016:")
print(hol[(hol.date >= "2016-08-10") & (hol.date <= "2016-08-31")].to_string(index=False))

# ---- where does the error live? naive same-weekday mean (last 8 weeks) on holdout A
print("\n== naive baseline on holdout A (2017-07-31..08-15): error share by family")
cA = pd.Timestamp("2017-07-30")
rows = []
for h in range(1, 17):
    t = cA + pd.Timedelta(days=h)
    back = [t - pd.Timedelta(days=7 * k) for k in range(1, 9) if t - pd.Timedelta(days=7 * k) <= cA]
    back = [t - pd.Timedelta(days=7 * k) for k in range(1, 12)]
    back = [b for b in back if b <= cA][:8]
    pred = Y[back].mean(axis=1)
    rows.append((pred - Y[t]) ** 2)
se = pd.concat(rows, axis=1)
print("baseline RMSLE holdout A:", round(float(np.sqrt(se.values.mean())), 4))
fam = se.groupby(level="family").mean().mean(axis=1)
tab = pd.DataFrame({"rmsle": np.sqrt(fam), "share_se": fam / fam.sum(),
                    "mean_log_sales": Y.loc[:, cA - pd.Timedelta(days=55):cA].groupby(level="family").mean().mean(axis=1),
                    "zero_day_share": (S.loc[:, cA - pd.Timedelta(days=55):cA] == 0).groupby(level="family").mean().mean(axis=1)})
print(tab.sort_values("share_se", ascending=False).round(3).to_string())
print("by horizon day RMSLE:", np.round(np.sqrt(se.mean(axis=0).values), 3).tolist())

# ---- school supplies seasonality
print("\n== SCHOOL AND OFFICE SUPPLIES, total units per day (Aug 1 - Sep 15) by year")
sc = train[train.family == "SCHOOL AND OFFICE SUPPLIES"].merge(stores[["store_nbr", "state", "city"]], on="store_nbr")
for yr in (2015, 2016, 2017):
    s = sc[(sc.date >= f"{yr}-08-01") & (sc.date <= f"{yr}-09-15")].groupby("date").sales.sum()
    print(yr, s.round(0).astype(int).tolist())
top = (sc[(sc.date >= "2017-08-01")].groupby("store_nbr").sales.sum().sort_values(ascending=False).head(12))
print("2017-08-01..15 top stores:", top.round(0).astype(int).to_dict())

# ---- public anchors
print("\n== public submission anchors")
files = {p.stem: p for p in sorted((SUBS / "nina2025_anchors").glob("*.csv"))}
files["hblend_v5"] = SUBS / "nina2025_hblend" / "submission.csv"
files["xiewenwei29"] = SUBS / "xiewenwei29" / "submission"
subs = {}
for name, p in files.items():
    d = pd.read_csv(p).set_index("id").sales.reindex(test.id.values)
    subs[name] = np.log1p(d.clip(lower=0).values)
    print(f"{name:12s} rows={d.notna().sum()} nan={d.isna().sum()} zeros={(d == 0).sum()} mean_log={subs[name].mean():.4f}")
names = list(subs)
D = pd.DataFrame(0.0, index=names, columns=names)
for a, b in combinations(names, 2):
    D.loc[a, b] = D.loc[b, a] = np.sqrt(np.mean((subs[a] - subs[b]) ** 2))
print("pairwise RMS distance in log1p space:")
print(D.round(4).to_string())


def blend_score(w, scores):
    """Exact LB score of an affine blend (sum w = 1) from component scores and pairwise distances."""
    ks = list(w)
    mse = sum(w[k] * scores[k] ** 2 for k in ks)
    mse -= 0.5 * sum(w[a] * w[b] * D.loc[a, b] ** 2 for a in ks for b in ks)
    return float(np.sqrt(mse))


known = {"0.37982": 0.37982, "0.37984": 0.37984, "0.38006": 0.38006, "0.38040": 0.38040}
print("identity check, log-space blend of anchors:")
print("  equal 4:", round(blend_score({k: 0.25 for k in known}, known), 5))
print("  equal 3 (82/06/40):", round(blend_score({"0.37982": 1 / 3, "0.38006": 1 / 3, "0.38040": 1 / 3}, known), 5))
# best affine blend of the 4 anchors by closed form on a grid of simplex weights
best = (9, None)
g = np.arange(0, 1.0001, 0.05)
for a in g:
    for b in g:
        for c in g:
            d = 1 - a - b - c
            if d < -1e-9:
                continue
            s = blend_score(dict(zip(known, (a, b, c, d))), known)
            if s < best[0]:
                best = (s, (round(a, 2), round(b, 2), round(c, 2), round(d, 2)))
print("  best simplex blend of 4 anchors:", best)

# day-1 jump in the anchors
tm = test.set_index("id")
day = tm.date.dt.day.reindex(test.id.values).values
print("mean log1p prediction by test day (per anchor):")
print(pd.DataFrame({n: pd.Series(v).groupby(day).mean() for n, v in subs.items()}).round(3).to_string())
lastwed = Y[[pd.Timestamp("2017-07-26"), pd.Timestamp("2017-08-02"), pd.Timestamp("2017-08-09")]].mean().round(3).tolist()
print("actual mean log1p on last 3 train Wednesdays:", lastwed)
print("actual mean log1p last 16 train days:", Y.loc[:, "2017-07-31":"2017-08-15"].mean().round(3).tolist())
