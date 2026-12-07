# Kaggle — Store Sales Time Series Forecasting

Người dùng viết tiếng Việt → luôn trả lời bằng tiếng Việt.

## Cài đặt trên máy mới
```bash
git lfs install && git lfs pull          # train.csv, *.zip, data/cache/*.npz nằm trong LFS
cd store-sales
python -m venv .venv                      # Python 3.12
.venv/Scripts/python -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
```
- Chạy script: `.venv/Scripts/python -I src/<script>.py` (từ thư mục `store-sales/`). Code dùng đường dẫn tương đối.
- Kaggle CLI / MCP cần token ở `~/.kaggle/access_token` (không có trong repo). Đặt `PYTHONIOENCODING=utf-8` để tránh lỗi encoding.
- `kaggle competitions submit` chạy được; `kaggle competitions submissions` lỗi HTTP 400 → đọc điểm qua MCP.

## Mục tiêu & trạng thái (cập nhật 2026-12-07)
- Mục tiêu: vượt rank 1 trên leaderboard (RMSLE, thấp hơn là tốt hơn). Rank 1 gần nhất: vuong sonhien **0.35989** (kiểm 07/12; #2 amoogle 0.36060, ~6 đội ở 0.3606–0.3609).
- **2026-12-07: `submissions/032_joint_t259.csv` LB = 0,36087** (dự đoán ≤ 0,36083, trượt 0,00004 do bước ép 0 thêm sau phép ghép); hiện ghi dưới đội "Dean Martin", hạng 6 ngày 08/12. Ghép lại có 032: ≤ 0,36079 (chưa nộp, chờ điểm probe_20…24). Dùng notebook công khai truong259 (R23 = 0,36248 + 9 anchor nhúng kèm điểm LB, giải mã ra `submissions/A*_pub_t259_*`, `B*_…`, điểm ở `logs/external_scores.csv`) + ghép affine `probe_groups.py fit <name> -0.3`. Đã tạo 5 file dò `probe_20…24` (LINGERIE, cửa hàng 18, LIQUOR, SEAFOOD, ngày 20/08; `probe_groups.py make` hỗ trợ tag `S<store>`). JOURNAL 5.46. Mỗi phiên: quét notebook mới theo ngày chạy (`search_notebooks` sortBy DateRun).
- Tốt nhất đã nộp: `029_joint_own` = 0.36346. Tốt nhất chỉ dùng mô hình tự xây (không probing, không file công khai): `008_OWN3` = 0.37008.
- Đã sẵn sàng, chưa nộp: `submissions/015_joint_probe14.csv`, dự đoán ≤ 0.36558.
- 2026-12-07: đã nộp dò ngày P15–P19, nhưng lợi nhỏ (lệch theo ngày ≤ 0,03 log). Đã tạo **`submissions/031_joint_days.csv`, dự đoán ≤ 0,36336** (chính xác), chờ người dùng nộp. Không dò tiếp 11 ngày còn lại (JOURNAL 5.45). Hướng còn lại: nguồn dự báo mới khác xa (như P20).
- 2026-12-01: notebook nơ-ron mới `rouaanaim/store-sales-neural-demand-forecasts` (`ext/pub/rouaanaim_*`), rất khác các mô hình cây (d = 0,088 tới 014). P20 (bản gốc) LB = 0,36999. Phép ghép chung → **`submissions/016_joint_neural.csv` = 0,36410 trên LB** (dự đoán ≤ 0,36413), hạng 3 ngày 02/12. 015 không nộp (JOURNAL 5.33–5.34).
- 2026-12-03: **tốt nhất mọi loại: `029_joint_own` = 0,36346** (dò bảng + P20 + mô hình tự train mới, `probe_groups.py fit`; hạng 1 ngày 02/12: 0,36294). M19x (hai tầng + M14) = 0,37153 nhưng không thêm lợi cho hỗn hợp.
- 2026-12-03: tự train (≥1 DL + ≥1 không-DL, không dò bảng/file công khai) tốt nhất: **`028_OWN_exact_m17x` = 0,36699** (027 = 0,36709, 025 = 0,36732). 026 = 0,36747. Điểm mô hình đơn (đo/suy ra chính xác): M11big 0,37053, M14x 0,37117, M16 0,3713, M1sel 0,37184, M17x 0,37214, M17 0,3730, M12 0,3748. Công cụ: `experiments/final_blend.py`, `lb_calib.py`; mô hình mới M14/M16/M17 (JOURNAL 5.39–5.41). Hiệu chỉnh holdout→LB đánh giá quá cao kiến trúc mới (M14: dự đoán 0,3689, thật 0,37117).
- Từ 2026-11-24 người dùng cho phép: LB probing (`src/probe.py`, `src/probe_groups.py`) và dùng file dự báo công khai trong blend. Khi báo điểm luôn nói rõ đó là **một mô hình**, **blend mô hình tự xây**, hay **có probing / file công khai**.

Chi tiết: `store-sales/PLAN.md` (kế hoạch, sự thật đã đo) và `store-sales/JOURNAL.md` (toàn bộ lập luận, mục 5.x). Log nộp bài: `store-sales/logs/submissions.csv`.

## Yêu cầu môn học
Thầy cho phép mọi phương pháp, nhưng bài phải có **tối thiểu 1 phương pháp DL và 1 phương pháp không-DL** do nhóm tự xây. Từ 02/12 đã đáp ứng: DL tự xây = M10, M11, M14, M16, M17, M19 (PyTorch, `src/models/`); không-DL = M1, M7, M7g (LightGBM), M12. P20 là notebook công khai, không tính là của nhóm.

## Quy tắc làm việc
- **KHÔNG BAO GIỜ tự nộp bài.** Claude chỉ chuẩn bị file + điểm dự đoán; người dùng tự nộp rồi dán điểm lại.
- Ghi dự đoán vào `logs/submissions.csv` **trước** khi nộp và theo dõi tỉ lệ đoán đúng.
- **Mỗi quyết định** (chọn/bỏ mô hình, đề xuất nộp, sửa dữ liệu, đổi kế hoạch) → thêm một mục vào `store-sales/JOURNAL.md` theo mẫu cuối file: tình huống → bằng chứng (số) → lập luận → quyết định → kết quả → bài học. Ghi rõ "tính chính xác" hay "ước đoán"; ghi cả sai lầm.
- Đo khoảng cách d trên tập test trước khi đưa ra khoảng điểm dự đoán. Holdout A/T1 không đáng tin cho thay đổi < ~0.002.

## Bài học quan trọng
- Panel mặc định là `v2` (sửa ngày cửa hàng đóng cửa). `v3` (`PANEL_VERSION=v3`) đã thử và **tệ hơn** trên LB.
- Cửa sổ backtest B phải loại cửa hàng 18 và 25 (`src/backtest.py`).
- Day-16 promo fix: chọn lọc chỉ giúp M1; M7/M7g giữ fix đầy đủ (`src/pipeline.py`).
