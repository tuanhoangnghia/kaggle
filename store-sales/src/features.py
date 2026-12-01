"""M1 direct multi-horizon features (PLAN.md 5.1).

One row = (series s, cutoff c, horizon h in 1..16), target Y[s, c+h].
Everything uses Y up to c only; promo / holidays / calendar / oil are known for t.
"""
import numpy as np
import pandas as pd

from panel import DATES, HOL_COLS, di

EQ0, EQ1 = di("2016-04-16"), di("2016-05-31")
H = 16


def _nm(a):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(a, axis=1)


def _ns(a):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(a, axis=1)


class FeatureBuilder:
    def __init__(self, d, P=None, extra=False):
        self.extra = extra
        self.Y = d["Y"]
        self.P = d["P"] if P is None else P
        self.HOL = d["HOL"]
        self.OIL = d["OIL"]
        keys = d["keys"]
        st = d["stores"].set_index("store_nbr")
        self.store_idx = (keys.store_nbr.values - 1).astype(int)
        assert (d["stores"].store_nbr.values == np.arange(1, 55)).all()
        self.fam_code = pd.Categorical(keys.family).codes.astype(np.int16)
        self.cat = pd.DataFrame({
            "store_nbr": keys.store_nbr.values.astype(np.int16),
            "family": self.fam_code,
            "city": pd.Categorical(st.loc[keys.store_nbr, "city"]).codes.astype(np.int16),
            "state": pd.Categorical(st.loc[keys.store_nbr, "state"]).codes.astype(np.int16),
            "type": pd.Categorical(st.loc[keys.store_nbr, "type"]).codes.astype(np.int16),
            "cluster": st.loc[keys.store_nbr, "cluster"].values.astype(np.int16),
        })
        nT = self.Y.shape[1]
        pos = np.where(np.nan_to_num(self.Y) > 0, np.arange(nT)[None, :], -1)
        self.last_pos = np.maximum.accumulate(pos, axis=1)  # last sale idx <= t
        first = np.where((np.nan_to_num(self.Y) > 0).any(1), (np.nan_to_num(self.Y) > 0).argmax(1), 10 ** 6)
        self.first_sale = first
        self.hol_any = self.HOL.max(axis=2)

    def build(self, c: int, Ymask_after: int | None = None):
        """Rows for cutoff index c. Y beyond Ymask_after is treated unknown (target NaN)."""
        Y, P = self.Y, self.P
        nS = Y.shape[0]
        f = {}
        f["last"] = Y[:, c]
        m = {}
        for k in (3, 7, 14, 28, 56, 112):
            m[k] = _nm(Y[:, c - k + 1:c + 1])
            f[f"mean_{k}"] = m[k]
        for k in (7, 28, 112):
            f[f"std_{k}"] = _ns(Y[:, c - k + 1:c + 1])
        f["d_7_28"] = m[7] - m[28]
        f["d_28_112"] = m[28] - m[112]
        f["zeros_14"] = (Y[:, c - 13:c + 1] == 0).sum(1)
        f["zeros_56"] = (Y[:, c - 55:c + 1] == 0).sum(1)
        lp = self.last_pos[:, c]
        f["since_sale"] = np.where(lp >= 0, np.minimum(c - lp, 400), 400)
        f["age"] = np.clip(c - self.first_sale, -1, 2000)
        f["promo_14"] = P[:, c - 13:c + 1].sum(1)
        f["promo_56"] = P[:, c - 55:c + 1].sum(1)
        f["promo_next16"] = P[:, c + 1:c + 17].sum(1)
        ly = c - 364
        f["ly_mean28"] = _nm(Y[:, ly - 27:ly + 1])
        f["ly_change16"] = _nm(Y[:, ly + 1:ly + 17]) - f["ly_mean28"]
        f["level_vs_ly"] = m[28] - f["ly_mean28"]
        s14 = pd.Series(m[14])
        f["store_mean14"] = s14.groupby(self.store_idx).transform("mean").values
        f["fam_mean14"] = s14.groupby(self.fam_code).transform("mean").values
        f["store_trend"] = pd.Series(m[7] - m[28]).groupby(self.store_idx).transform("mean").values
        if self.extra:
            for k in range(1, 21):
                f[f"lag_c{k}"] = Y[:, c - k]
            f["ewm7"] = (Y[:, c - 27:c + 1] * (0.75 ** np.arange(27, -1, -1))[None, :]).sum(1) /                 np.where(np.isnan(Y[:, c - 27:c + 1]), 0, 0.75 ** np.arange(27, -1, -1)[None, :]).sum(1).clip(1e-6)
        base = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()})
        base = pd.concat([self.cat, base], axis=1)

        # same-weekday means keyed by r = (c - t) mod 7
        dow = {}
        for r in range(7):
            d0 = c - r
            for N in (4, 12, 52):
                idx = d0 - 7 * np.arange(N)
                dow[(r, N)] = _nm(Y[:, idx])

        out = []
        promo_mean56 = np.log1p(f["promo_56"] / 56.0)
        for h in range(1, H + 1):
            t = c + h
            r = (c - t) % 7
            g = {}
            g["h"] = np.full(nS, h)
            g["dow4"] = dow[(r, 4)]
            g["dow12"] = dow[(r, 12)]
            g["dow52"] = dow[(r, 52)]
            g["dow4_m28"] = dow[(r, 4)] - m[28]
            g["dow12_m28"] = dow[(r, 12)] - m[28]
            g["dow52_m112"] = dow[(r, 52)] - m[112]
            g["y_t364"] = Y[:, t - 364]
            g["ly_win7"] = _nm(Y[:, t - 367:t - 360])
            dt = DATES[t]
            g["dow"] = np.full(nS, dt.dayofweek)
            g["dom"] = np.full(nS, dt.day)
            g["month"] = np.full(nS, dt.month)
            g["doy"] = np.full(nS, dt.dayofyear)
            g["payday"] = np.full(nS, int(dt.day == 15 or dt.is_month_end))
            g["after_pay"] = np.full(nS, int(dt.day in (1, 16)))
            pt = P[:, t]
            g["promo_t"] = pt
            g["promo_tm1"] = P[:, t - 1]
            g["promo_tp1"] = P[:, t + 1] if t + 1 < P.shape[1] else pt
            g["promo_rel"] = np.log1p(pt) - promo_mean56
            if self.extra:
                T_ = P.shape[1]
                g["promo_tm2"] = P[:, t - 2]
                g["promo_tp2"] = P[:, min(t + 2, T_ - 1)]
                g["promo_rel28"] = np.log1p(pt) - np.log1p(P[:, c - 27:c + 1].mean(1))
                g["y_t7_known"] = Y[:, t - 7] if t - 7 <= c else Y[:, c - ((c - t) % 7)]
            hol = self.HOL[self.store_idx, t, :]
            for j, name in enumerate(HOL_COLS):
                g[name] = hol[:, j]
            g["hol_any_m1"] = self.hol_any[self.store_idx, t - 1]
            tp1 = min(t + 1, self.hol_any.shape[1] - 1)
            g["hol_any_p1"] = self.hol_any[self.store_idx, tp1]
            g["oil_t"] = np.full(nS, self.OIL[t])
            g["oil_ch28"] = np.full(nS, self.OIL[t] - self.OIL[t - 28])
            gd = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in g.items()})
            y = Y[:, t].copy()
            if Ymask_after is not None and t > Ymask_after:
                y[:] = np.nan
            gd["_y"] = y
            gd["_s"] = np.arange(nS, dtype=np.int32)
            gd["_t"] = t
            out.append(pd.concat([base, gd], axis=1))
        df = pd.concat(out, ignore_index=True)
        # drop series never sold by cutoff
        df = df[df.age >= 0]
        return df


CAT_COLS = ["store_nbr", "family", "city", "state", "type", "cluster"]


def make_train(fb: FeatureBuilder, fc: int, first_date="2015-01-01", step=7):
    """Rows for cutoffs fc-7, fc-14, ... >= first_date; targets restricted to <= fc."""
    first = di(first_date)
    parts = []
    c = fc - step
    while c >= first:
        if not (EQ0 <= c <= EQ1):
            df = fb.build(c, Ymask_after=fc)
            df = df[df._y.notna() & ~df._t.between(EQ0, EQ1)]
            parts.append(df)
        c -= step
    return pd.concat(parts, ignore_index=True)
