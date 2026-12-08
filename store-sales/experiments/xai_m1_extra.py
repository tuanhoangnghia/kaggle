"""XAI bổ sung cho M1sel (chạy sau experiments/xai_m1.py, dùng lại mô hình và SHAP đã lưu).

1. Phân rã trong từng chuỗi: phi_c[s,h] = phi[s,h] - mean_h phi[s,.]  (cộng tính, nên tổng nhóm vẫn
   giải thích đúng pred[s,h] - mean_h pred[s,.]: cái gì làm các ngày trong 16 ngày khác nhau).
2. Ngày 16/08: SHAP của nhóm khuyến mãi khi dùng số khuyến mãi gốc so với bản sửa "sel" (8 họ hàng).
Chạy từ store-sales/: .venv/Scripts/python -I experiments/xai_m1_extra.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from features import FeatureBuilder  # noqa: E402
from panel import di, load, p16fix  # noqa: E402
from xai_m1 import GROUPS, OUT  # noqa: E402

z = np.load(OUT / "shap_test.npz", allow_pickle=False)
phi, s, t, feats = z["phi"], z["s"], z["t"], list(z["feats"])
gidx = {g: [feats.index(f) for f in fs] for g, fs in GROUPS.items()}
grp = pd.DataFrame({g: phi[:, ix].sum(1) for g, ix in gidx.items()})
grp["_s"] = s
cen = grp.drop(columns="_s") - grp.groupby("_s").transform("mean")
pred = phi.sum(1)
within = pred - pd.Series(pred).groupby(s).transform("mean").values
print("kiểm tra: max |sum nhóm (đã trừ tb chuỗi) - (pred - tb chuỗi)| =",
      float(np.abs(cen.sum(1).values - within).max()))
w = cen.abs().mean().sort_values(ascending=False)
w.to_csv(OUT / "group_within_series.csv", header=["mean_abs"])
print("Trong từng chuỗi (mean |SHAP| đã trừ trung bình chuỗi):")
print(w.round(4))
print("độ lệch chuẩn trong chuỗi của dự báo:", float(np.sqrt(np.mean(within ** 2))))

# 2. ngày 16/08: khuyến mãi gốc vs bản sửa
d = load()
fc = di("2017-08-15")
bst = lgb.Booster(model_file=str(OUT / "m1sel_seed0.txt"))
keys = d["keys"]
SEL = ["SCHOOL AND OFFICE SUPPLIES", "LAWN AND GARDEN", "LINGERIE", "HOME AND KITCHEN I",
       "HOME AND KITCHEN II", "LIQUOR,WINE,BEER", "DELI", "BEAUTY"]
ip = [feats.index(f) for f in GROUPS["Khuyến mãi"]]
res = {}
for tag, P in (("gốc", d["P"]), ("sel", p16fix(d["P"], "sel"))):
    te = FeatureBuilder(d, P=P).build(fc)
    te = te[te._t == fc + 1]
    S = bst.predict(te[feats], pred_contrib=True)
    res[tag] = pd.DataFrame({"family": keys.family.values[te._s.values], "promo_t": te.promo_t.values,
                             "shap_promo": S[:, ip].sum(1), "pred": S.sum(1)})
a, b = res["gốc"], res["sel"]
tab = pd.DataFrame({"family": a.family, "promo_goc": a.promo_t, "promo_sel": b.promo_t,
                    "shap_goc": a.shap_promo, "shap_sel": b.shap_promo, "dpred": b.pred - a.pred})
ft = tab.groupby("family").mean()
ft["sel"] = ft.index.isin(SEL)
ft = ft.sort_values("dpred")
ft.to_csv(OUT / "day16_promo_by_family.csv")
print(ft[ft.sel].round(3).to_string())
print("8 họ hàng: tb thay đổi dự báo (log)", round(float(ft[ft.sel].dpred.mean()), 3),
      "; họ hàng khác:", round(float(ft[~ft.sel].dpred.abs().max()), 6))
