"""Panel matrices (PLAN.md section 5, common part).

Y   : (1782, 1704) float32 log1p(sales), NaN on 12-25, 01-01 and test days
P   : (1782, 1704) float32 onpromotion incl. test
HOL : (54, 1704, 7) int8 store-resolved holiday flags
OIL : (1704,) float32 ffill/bfill
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"

DATES = pd.date_range("2013-01-01", "2017-08-31")
LAST_TRAIN = pd.Timestamp("2017-08-15")
FIRST_TEST = pd.Timestamp("2017-08-16")
HOL_COLS = ["hol_nat", "hol_reg", "hol_loc", "bridge", "additional", "workday", "event"]


def di(d) -> int:
    return int((pd.Timestamp(d) - DATES[0]).days)


@lru_cache(maxsize=1)
def load():
    CACHE.mkdir(parents=True, exist_ok=True)
    # v2 = store-closure NaN fix (LB-validated 2026-11-17); v3 = v2 + family-wide zero days NaN
    version = os.environ.get("PANEL_VERSION", "v2")
    f = CACHE / f"panel_{version}.npz"
    stores = pd.read_csv(RAW / "stores.csv")
    if f.exists():
        z = np.load(f, allow_pickle=True)
        keys = pd.DataFrame({"store_nbr": z["store"], "family": z["family"]})
        return dict(Y=z["Y"], P=z["P"], HOL=z["HOL"], OIL=z["OIL"], keys=keys, stores=stores)

    tr = pd.read_csv(RAW / "train.csv", parse_dates=["date"],
                     dtype={"store_nbr": np.int16, "onpromotion": np.float32, "sales": np.float32})
    te = pd.read_csv(RAW / "test.csv", parse_dates=["date"],
                     dtype={"store_nbr": np.int16, "onpromotion": np.float32})
    keys = (tr[["store_nbr", "family"]].drop_duplicates()
            .sort_values(["store_nbr", "family"]).reset_index(drop=True))
    sid = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys))
    nS, nT = len(keys), len(DATES)

    Y = np.full((nS, nT), np.nan, np.float32)
    P = np.zeros((nS, nT), np.float32)
    for df, has_y in [(tr, True), (te, False)]:
        r = sid.reindex(pd.MultiIndex.from_frame(df[["store_nbr", "family"]])).values
        c = ((df.date - DATES[0]).dt.days).values
        if has_y:
            Y[r, c] = np.log1p(np.clip(df.sales.values, 0, None))
        P[r, c] = df.onpromotion.values
    for d in DATES[(DATES.month == 1) & (DATES.day == 1)]:
        Y[:, di(d)] = np.nan
    # 12-25 is absent from train -> already NaN
    # store closed (all families zero that day) -> unknown, not a real zero.
    # Fixes e.g. store 18 (closed Aug-Nov 2016) and 25 (Sep-Oct 2016) leaking zeros into last-year features.
    st_codes = keys.store_nbr.values
    n_closed = 0
    for s in np.unique(st_codes):
        r = np.where(st_codes == s)[0]
        tot = np.nansum(np.expm1(Y[r]), axis=0)
        closed = (tot == 0) & ~np.isnan(Y[r]).all(axis=0)
        Y[np.ix_(r, np.where(closed)[0])] = np.nan
        n_closed += int(closed.sum())
    print("store-closed store-days set to NaN:", n_closed)
    if version == "v3":
        # family sells nothing in ANY open store on a day, while it normally sells (28-day mean log>1):
        # missing national records (2014-15 blocks) or liquor bans (Sundays until 2016, elections) -> NaN
        fam = keys.family.values
        n_fz = 0
        last = int((pd.Timestamp("2017-08-15") - DATES[0]).days)
        for fm in np.unique(fam):
            r = np.where(fam == fm)[0]
            act = np.nan_to_num(Y[r, :last + 1])
            open_ = ~np.isnan(Y[r, :last + 1])
            allzero = (act.sum(0) == 0) & (open_.sum(0) > 0)
            norm = pd.Series(act.mean(0)).rolling(28, min_periods=7).mean().shift(1).values
            days = np.where(allzero & (norm > 1.0))[0]
            Y[np.ix_(r, days)] = np.nan
            n_fz += len(days)
        print("family-wide zero family-days set to NaN:", n_fz)

    # holidays resolved per store
    h = pd.read_csv(RAW / "holidays_events.csv", parse_dates=["date"])
    h = h[(h.transferred.astype(str) != "True")]
    HOL = np.zeros((len(stores), nT, 7), np.int8)
    st_idx = {s: i for i, s in enumerate(stores.store_nbr)}
    for _, row in h.iterrows():
        if row.date < DATES[0] or row.date > DATES[-1]:
            continue
        t = di(row.date)
        typ = row.type
        if row.locale == "National":
            mask = np.ones(len(stores), bool)
        elif row.locale == "Regional":
            mask = (stores.state == row.locale_name).values
        else:
            mask = (stores.city == row.locale_name).values
        if typ in ("Holiday", "Transfer"):
            col = {"National": 0, "Regional": 1, "Local": 2}[row.locale]
        else:
            col = {"Bridge": 3, "Additional": 4, "Work Day": 5, "Event": 6}[typ]
        HOL[mask, t, col] = 1

    oil = pd.read_csv(RAW / "oil.csv", parse_dates=["date"]).set_index("date").dcoilwtico
    OIL = oil.reindex(DATES).ffill().bfill().values.astype(np.float32)

    np.savez(f, Y=Y, P=P, HOL=HOL, OIL=OIL,
             store=keys.store_nbr.values, family=keys.family.values.astype(object))
    _ = st_idx
    return dict(Y=Y, P=P, HOL=HOL, OIL=OIL, keys=keys, stores=stores)


def p16fix(P: np.ndarray, mode: str = "d23") -> np.ndarray:
    P = P.copy()
    t16, t23 = di("2017-08-16"), di("2017-08-23")
    if mode == "d23":
        P[:, t16] = P[:, t23]
    elif mode == "sel":
        # only families where the day-16 spike proved spurious (LB S2a/S2b, 2026-11-16)
        fams = ["SCHOOL AND OFFICE SUPPLIES", "LAWN AND GARDEN", "LINGERIE", "HOME AND KITCHEN I",
                "HOME AND KITCHEN II", "LIQUOR,WINE,BEER", "DELI", "BEAUTY"]
        r = load()["keys"].family.isin(fams).values
        P[r, t16] = P[r, t23]
    elif mode == "min56":
        P[:, t16] = np.minimum(P[:, t16], P[:, t16 - 56:t16].max(axis=1))
    return P


if __name__ == "__main__":
    d = load()
    Y = d["Y"]
    print("Y", Y.shape, "nan frac train", np.isnan(Y[:, :di(LAST_TRAIN) + 1]).mean().round(4))
    print("P test sum per day", d["P"][:, di(FIRST_TEST):].sum(0).astype(int))
    print("HOL per col", d["HOL"].sum((0, 1)))
    print(d["keys"].head())
