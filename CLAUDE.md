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
- **2026-12-08 (tối, JOURNAL 5.52–5.53): tốt nhất mọi loại `044_joint_pub2` = 0,35845** (dự đoán ≤ 0,35846). Hạng 1 nhảy lên 0,35369 do hàng loạt đội mới tạo trong ngày. Lợi đến từ 23 file công khai **đã biết điểm**, lấy điểm từ trang Code sắp theo Public Score hoặc từ tên file (`logs/external_scores_pub2.csv`, `submissions/pub2/`, `experiments/pub_pilot.py`). `probe_groups.py fit` tự đọc mọi `logs/external_scores_*.csv`. API và Meta Kaggle không có điểm notebook của cuộc thi này. Kiểm anchor bằng trị riêng của Gram suy ra; file output đặt tên theo điểm có thể là file trộn (markbquant). Bước tiếp: lấy thêm điểm notebook ngoài top 20 trên trang Code, rồi nộp `probe_35…69`.
- **2026-12-08 (khuya, JOURNAL 5.54–5.56):**
  - 045 = **0,35804** (dự đoán ≤ 0,35803).
  - **Tốt nhất: `046_joint_pub3b` = 0,35739** (dự đoán ≤ 0,35740).
  - **Chuyển máy: đọc `store-sales/HANDOFF.md` trước.** File này gồm cách cài, phương pháp, quy trình lấy anchor, các bẫy và việc tiếp theo.
  - Bẫy: điểm trên trang Code là Best Score, thường thuộc phiên bản cũ, nên phải tải output đúng phiên bản (`logs/code_page_best_versions.csv`, MCP `versionNumber`).
  - Kiểm PSD chung toàn bộ anchor bằng `experiments/pub3_joint_psd.py`.
- **2026-12-08 (đêm, JOURNAL 5.50): đã tạo sẵn để nộp:**
  - 18 file mô hình tự train mới `cand_m2x_*`. Ước lượng điểm qua `experiments/night_eval.py`.
  - 35 file dò `probe_35…69`: 33/33 họ hàng, 14 cửa hàng, 15 vector `V*`.
  - Thứ tự nộp nằm trong JOURNAL 5.50: **041 trước** → 10 mô hình khác biệt → các file dò → mô hình gần trùng.
  - Máy Linux không có token Kaggle, nên không quét được notebook mới.
- 2026-12-08 (tối): **`041_joint_m22.csv` ≤ 0,35986** (chính xác, p99 0,35988), dưới hạng 1 07/12 (0,35989); chờ nộp. M22 zinb (`src/models/m22.py`) = 0,37025, mô hình đơn tốt nhất của nhóm. Tự train tốt nhất trên giấy: `042_OWN_exact_m22.csv` ≤ 0,36673. Sẵn sàng: `probe_35…39`.
- 2026-12-08: **tốt nhất mọi loại: `036_joint_old4` = 0,36037, hạng 2** (dự đoán ≤ 0,36036). Gồm dò bảng + file công khai + mô hình tự train mới: M20 zinb 0,37095, M23 Tweedie 0,37745, M21x 0,37940, M6 0,37508, M13 0,37793, M15 0,38301, M2 0,38646. Mỗi mô hình mới chỉ thêm 0,00003–0,00014 (JOURNAL 5.48–5.49). Đang train M22 zinb (GPU) và M24 Tweedie trên đặc trưng M11 (CPU). Đã dò PR20–24 → `037_joint_probe24.csv` ≤ 0,36009 (chưa nộp). Sẵn sàng: `probe_25…29` (16/08, S25, S52, S44, MEATS).
- 2026-12-08: **M20 (đầu ra phân phối bins/ZINB trên M11, `src/models/m20.py`)**: mô hình đơn tốt nhất trên holdout (A 0,384/0,383). `cand_m20_bins.csv` và `cand_m20_zinb.csv` đã sẵn, chờ nộp. Nếu bins ≤ ~0,3709 thì phép ghép chung vượt hạng 1 (`experiments/scenario_fit.py`). Đang chạy M22 (thân M14 + đầu ra phân phối) và M21 (tuyến tính theo chuỗi). JOURNAL 5.47–5.48.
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
