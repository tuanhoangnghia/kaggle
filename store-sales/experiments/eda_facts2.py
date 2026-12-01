"""Second fact pass for PLAN.md. Run: .venv/Scripts/python -I experiments/eda_facts2.py"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SUBS = ROOT / "data" / "public_subs"
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)

train = pd.read_csv(RAW / "train.csv", parse_dates=["date"])
test = pd.read_csv(RAW / "test.csv", parse_dates=["date"])
stores = pd.read_csv(RAW / "stores.csv")

print("== stores by city")
print(stores.groupby(["state", "city"]).store_nbr.apply(list).to_string())
print("types", stores.groupby("type").store_nbr.apply(list).to_dict())

a = pd.read_csv(SUBS / "nina2025_anchors" / "0.37984.csv").merge(test, on="id")
b = pd.read_csv(SUBS / "nina2025_anchors" / "0.38040.csv").merge(test, on="id")
a["lp"] = np.log1p(a.sales)
a["lp40"] = np.log1p(b.sales.values)
a["day"] = a.date.dt.day

recent = train[train.date >= "2017-07-19"].copy()
recent["lp"] = np.log1p(recent.sales)
rec_mean = recent.groupby("family").lp.mean().rename("actual_last28")
rec_wed = recent[recent.date.dt.dayofweek == 2].groupby("family").lp.mean().rename("actual_last4_wed")

g = a.groupby("family")
tab = pd.DataFrame({
    "pred_mean": g.lp.mean(),
    "pred_day16": a[a.day == 16].groupby("family").lp.mean(),
    "pred_day23": a[a.day == 23].groupby("family").lp.mean(),
    "pred_day30": a[a.day == 30].groupby("family").lp.mean(),
}).join(rec_mean).join(rec_wed)
tab["jump16_vs_23"] = tab.pred_day16 - tab.pred_day23
tab["pred_minus_last28"] = tab.pred_mean - tab.actual_last28
tab["rms_84_vs_40"] = np.sqrt(((a.lp - a.lp40) ** 2).groupby(a.family).mean())
tab["zero_rows"] = (a.sales == 0).groupby(a.family).sum()
print("\n== anchor 0.37984 by family (log1p space)")
print(tab.round(3).sort_values("jump16_vs_23", ascending=False).to_string())
print("overall jump16_vs_23:", round(float(tab.jump16_vs_23.mean()), 4))
# cost if the day-16 jump is fully spurious: replace day16 by day23 prediction, measure distance
d16 = a[a.day == 16].set_index(["store_nbr", "family"]).lp
d23 = a[a.day == 23].set_index(["store_nbr", "family"]).lp.reindex(d16.index)
print("mean sq diff day16 vs day23 predictions:", round(float(((d16 - d23) ** 2).mean()), 5),
      "-> spread over all rows:", round(float(((d16 - d23) ** 2).mean()) / 16, 6))

# school supplies detail
sc = a[a.family == "SCHOOL AND OFFICE SUPPLIES"].merge(stores[["store_nbr", "city"]], on="store_nbr")
act = train[(train.family == "SCHOOL AND OFFICE SUPPLIES") & (train.date >= "2017-08-01")]
cmp_ = pd.DataFrame({
    "pred_mean_sales": sc.groupby("store_nbr").sales.mean(),
    "pred_first": sc[sc.day == 16].set_index("store_nbr").sales,
    "pred_last": sc[sc.day == 31].set_index("store_nbr").sales,
    "actual_aug1_15": act.groupby("store_nbr").sales.mean(),
    "actual_aug9_15": act[act.date >= "2017-08-09"].groupby("store_nbr").sales.mean(),
}).join(stores.set_index("store_nbr").city)
print("\n== SCHOOL AND OFFICE SUPPLIES: anchor forecast vs Aug 2017 actuals, stores with any activity")
print(cmp_[(cmp_.actual_aug1_15 > 1) | (cmp_.pred_mean_sales > 1)].round(1).to_string())
sc16 = train[(train.family == "SCHOOL AND OFFICE SUPPLIES") & (train.date >= "2016-08-01") & (train.date <= "2016-09-30")]
top = [44, 45, 46, 47, 48, 49, 50, 9]
print("2016 daily totals for stores", top, "Aug16-Aug31:",
      sc16[sc16.store_nbr.isin(top) & (sc16.date >= "2016-08-16") & (sc16.date <= "2016-08-31")].groupby("date").sales.sum().astype(int).tolist())

# volume tiers: where is anchor disagreement concentrated
lvl = recent.groupby(["store_nbr", "family"]).lp.mean().rename("lvl").reset_index()
a = a.merge(lvl, on=["store_nbr", "family"])
a["tier"] = pd.cut(a.lvl, [-1, 0.01, 1, 2, 4, 6, 20], labels=["dead", "0-1", "1-2", "2-4", "4-6", "6+"])
t = a.groupby("tier", observed=True).agg(rows=("lp", "size"), rms_84_vs_40=("lp", lambda s: 0))
t["rms_84_vs_40"] = np.sqrt(((a.lp - a.lp40) ** 2).groupby(a.tier, observed=True).mean())
t["share_rows"] = t.rows / len(a)
print("\n== rows by recent level tier (mean log1p over last 28 train days)")
print(t.round(4).to_string())

# holdout A noise floor by tier: RMSE of 'last 28 day same-weekday mean' as a proxy for inherent noise
P = train[train.date >= "2017-05-01"].copy()
P["lp"] = np.log1p(P.sales)
piv = P.pivot(index=["store_nbr", "family"], columns="date", values="lp")
hold = piv.loc[:, "2017-07-31":"2017-08-15"]
base = pd.concat([piv[[d - pd.Timedelta(days=7 * k) for k in range(1, 9) if (d - pd.Timedelta(days=7 * k)) <= pd.Timestamp("2017-07-30")][:6]].mean(axis=1).rename(d) for d in hold.columns], axis=1)
se = ((base - hold) ** 2).mean(axis=1).rename("se").reset_index().merge(lvl, on=["store_nbr", "family"])
se["tier"] = pd.cut(se.lvl, [-1, 0.01, 1, 2, 4, 6, 20], labels=["dead", "0-1", "1-2", "2-4", "4-6", "6+"])
tt = se.groupby("tier", observed=True).se.agg(["mean", "size"])
tt["share_of_total_se"] = tt["mean"] * tt["size"] / (tt["mean"] * tt["size"]).sum()
print("\n== naive baseline squared error on holdout A by level tier")
print(tt.round(4).to_string())

# blend arithmetic table: two models, anchor blend score 0.37930, candidate score M, distance d
print("\n== predicted LB of the optimal 2-way blend: anchor-blend 0.37930 with candidate (score, distance)")
A = 0.37930 ** 2
rows = {}
for m in (0.376, 0.378, 0.380, 0.383, 0.386, 0.390):
    rows[m] = {}
    for d in (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
        M = m * m
        tstar = np.clip((A - M + d * d) / (2 * d * d), 0, 1)
        rows[m][d] = round(float(np.sqrt((1 - tstar) * A + tstar * M - tstar * (1 - tstar) * d * d)), 4)
print(pd.DataFrame(rows).T.to_string())
