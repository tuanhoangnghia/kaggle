"""XAI cho M1sel: giá trị SHAP (TreeSHAP của LightGBM, pred_contrib=True) trên 28.512 dòng test.

Chạy từ store-sales/:  .venv/Scripts/python -I experiments/xai_m1.py
Train lại M1sel 1 seed (seed 0, cùng tham số, p16="sel"), lưu mô hình, tính SHAP và ghi ra logs/xai/.
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from features import CAT_COLS, FeatureBuilder, make_train  # noqa: E402
from m1 import PARAMS, WINDOWS, zero_rule  # noqa: E402
from panel import DATES, HOL_COLS, di, load, p16fix  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "logs" / "xai"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "Mức gần đây": ["last", "mean_3", "mean_7", "mean_14", "mean_28", "mean_56", "mean_112",
                    "std_7", "std_28", "std_112", "d_7_28", "d_28_112"],
    "Cùng thứ trong tuần": ["dow4", "dow12", "dow52", "dow4_m28", "dow12_m28", "dow52_m112"],
    "Cùng kỳ năm trước": ["ly_mean28", "ly_change16", "level_vs_ly", "y_t364", "ly_win7"],
    "Khuyến mãi": ["promo_14", "promo_56", "promo_next16", "promo_t", "promo_tm1", "promo_tp1", "promo_rel"],
    "Hoạt động bán": ["zeros_14", "zeros_56", "since_sale", "age"],
    "Cửa hàng / họ hàng": ["store_mean14", "fam_mean14", "store_trend"],
    "Lịch, ngày lễ, giá dầu": ["h", "dow", "dom", "month", "doy", "payday", "after_pay", *HOL_COLS,
                               "hol_any_m1", "hol_any_p1", "oil_t", "oil_ch28"],
    "Biến phân loại": CAT_COLS,
}


def main():
    d = load()
    fc = di(WINDOWS["test"])
    P = p16fix(d["P"], "sel")
    fb = FeatureBuilder(d, P=P)
    t0 = time.time()
    tr = make_train(fb, fc)
    te = fb.build(fc)
    feats = [c for c in tr.columns if not c.startswith("_")]
    cats = [c for c in CAT_COLS if c in feats]
    grouped = sum(GROUPS.values(), [])
    assert sorted(grouped) == sorted(feats), set(feats) ^ set(grouped)
    print(f"train rows {len(tr):,} feats {len(feats)} build {time.time() - t0:.0f}s", flush=True)
    ds = lgb.Dataset(tr[feats], tr._y.values, categorical_feature=cats, free_raw_data=True)
    del tr
    mpath = OUT / "m1sel_seed0.txt"
    if mpath.exists():
        bst = lgb.Booster(model_file=str(mpath))
    else:
        t1 = time.time()
        bst = lgb.train(dict(PARAMS, seed=0), ds, num_boost_round=800)
        bst.save_model(str(mpath))
        print(f"train {time.time() - t1:.0f}s", flush=True)

    X = te[feats]
    raw = bst.predict(X)
    t1 = time.time()
    S = bst.predict(X, pred_contrib=True)  # (n, F+1), cột cuối là giá trị nền
    print(f"shap {time.time() - t1:.0f}s", flush=True)
    phi, base = S[:, :-1], S[:, -1]
    err = float(np.abs(phi.sum(1) + base - raw).max())
    print(f"kiểm tra cộng tính: max |sum(phi)+base - pred| = {err:.2e}")

    # so với M1sel 3 seed đã nộp
    M = np.zeros((d["Y"].shape[0], 16), np.float32)
    M[te._s.values, te._t.values - fc - 1] = np.clip(raw, 0, None)
    M, _ = zero_rule(M, d["Y"], fc)
    ref = np.load(ROOT / "preds" / "m1sel" / "test.npy")
    dist = float(np.sqrt(np.mean((M - ref) ** 2)))
    print(f"d(1 seed, M1sel 3 seed) = {dist:.4f}")

    np.savez_compressed(OUT / "shap_test.npz", phi=phi.astype(np.float32), base=base.astype(np.float32),
                        X=X.values.astype(np.float32), s=te._s.values, t=te._t.values, feats=np.array(feats))

    absphi = np.abs(phi)
    feat_imp = pd.DataFrame({"feature": feats, "mean_abs": absphi.mean(0)}).sort_values("mean_abs", ascending=False)
    gidx = {g: [feats.index(f) for f in fs] for g, fs in GROUPS.items()}
    feat_imp["group"] = feat_imp.feature.map({f: g for g, fs in GROUPS.items() for f in fs})
    feat_imp.to_csv(OUT / "feature_mean_abs.csv", index=False)
    # SHAP theo nhóm = tổng SHAP các đặc trưng trong nhóm (cộng tính nên hợp lệ), rồi lấy trung bình |.|
    grp = pd.DataFrame({g: phi[:, ix].sum(1) for g, ix in gidx.items()})
    gimp = grp.abs().mean().sort_values(ascending=False)
    gimp.to_csv(OUT / "group_mean_abs.csv", header=["mean_abs"])
    h = te.h.values.astype(int)
    by_h = grp.abs().groupby(h).mean()
    by_h.to_csv(OUT / "group_by_h.csv")

    keys = d["keys"]
    fam = keys.family.values[te._s.values]
    store = keys.store_nbr.values[te._s.values]
    # khuyến mãi: SHAP của promo_t + promo_rel theo mức khuyến mãi
    ip = [feats.index("promo_t"), feats.index("promo_rel"), feats.index("promo_tm1"), feats.index("promo_tp1")]
    pr = pd.DataFrame({"promo_t": X.promo_t.values, "shap_promo": phi[:, ip].sum(1), "family": fam, "t": te._t.values})
    pr["bin"] = pd.cut(pr.promo_t, [-0.5, 0.5, 5.5, 20.5, 50.5, 1e9], labels=["0", "1–5", "6–20", "21–50", ">50"])
    pb = pr.groupby("bin", observed=True).shap_promo.agg(["mean", "count"])
    pb.to_csv(OUT / "promo_bins.csv")
    print(pb)
    # ngày 16/08 so với các ngày khác
    t16 = di("2017-08-16")
    dd = pr.groupby(pr.t == t16).shap_promo.agg(lambda v: np.abs(v).mean())
    print("mean |SHAP khuyến mãi|, ngày 16/08 vs còn lại:", dd.to_dict())

    # SHAP của nhóm khuyến mãi theo họ hàng, chỉ ngày có khuyến mãi
    pf = pr[pr.promo_t > 0].groupby("family").shap_promo.mean().sort_values(ascending=False)
    pf.to_csv(OUT / "promo_by_family.csv", header=["mean_shap"])

    # giải thích cục bộ: vài dòng cụ thể
    def local(st, fm, date):
        i = np.where((store == st) & (fam == fm) & (te._t.values == di(date)))[0][0]
        row = pd.DataFrame({"feature": feats, "value": X.iloc[i].values, "shap": phi[i]})
        row = row.reindex(row.shap.abs().sort_values(ascending=False).index)
        info = dict(store=st, family=fm, date=date, base=float(base[i]), pred=float(raw[i]),
                    pred_sales=float(np.expm1(raw[i])))
        return info, row

    cases = [(44, "GROCERY I", "2017-08-16"), (44, "SCHOOL AND OFFICE SUPPLIES", "2017-08-26"),
             (25, "PRODUCE", "2017-08-20"), (1, "BEVERAGES", "2017-08-19")]
    rows = []
    for st, fm, date in cases:
        info, row = local(st, fm, date)
        print(info)
        print(row.head(8).to_string(index=False))
        top = row.head(6)
        rest = float(row.shap.iloc[6:].sum())
        for _, r in top.iterrows():
            rows.append({**info, "feature": r.feature, "value": r.value, "shap": r.shap})
        rows.append({**info, "feature": "(các đặc trưng còn lại)", "value": np.nan, "shap": rest})
    pd.DataFrame(rows).to_csv(OUT / "local_cases.csv", index=False)

    print("\nTop 15 đặc trưng:")
    print(feat_imp.head(15).to_string(index=False))
    print("\nTheo nhóm:")
    print(gimp)
    print("\nTheo h (nhóm):")
    print(by_h.round(3).to_string())


if __name__ == "__main__":
    main()
