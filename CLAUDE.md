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

## Mục tiêu & trạng thái (cập nhật 2026-12-01)
- Mục tiêu: vượt rank 1 trên leaderboard (RMSLE, thấp hơn là tốt hơn). Rank 1 gần nhất: amoogle 0.36294 (kiểm 02/12).
- Tốt nhất đã nộp: `014_joint_probe9` = 0.36631. Tốt nhất chỉ dùng mô hình tự xây (không probing, không file công khai): `008_OWN3` = 0.37008.
- Đã sẵn sàng, chưa nộp: `submissions/015_joint_probe14.csv`, dự đoán ≤ 0.36558.
- Đang làm: probe theo ngày P15–P19 (08-29, 08-28, 08-18, 08-19, 08-26). Khi có điểm: `python src/probe_groups.py fit 016_...`.
- 2026-12-01: notebook nơ-ron mới `rouaanaim/store-sales-neural-demand-forecasts` (`ext/pub/rouaanaim_*`), rất khác các mô hình cây (d = 0,088 tới 014). P20 (bản gốc) LB = 0,36999. Phép ghép chung → **`submissions/016_joint_neural.csv` = 0,36410 trên LB** (dự đoán ≤ 0,36413), hạng 3 ngày 02/12. 015 không nộp (JOURNAL 5.33–5.34).
- Từ 2026-11-24 người dùng cho phép: LB probing (`src/probe.py`, `src/probe_groups.py`) và dùng file dự báo công khai trong blend. Khi báo điểm luôn nói rõ đó là **một mô hình**, **blend mô hình tự xây**, hay **có probing / file công khai**.

Chi tiết: `store-sales/PLAN.md` (kế hoạch, sự thật đã đo) và `store-sales/JOURNAL.md` (toàn bộ lập luận, mục 5.x). Log nộp bài: `store-sales/logs/submissions.csv`.

## Yêu cầu môn học
Thầy cho phép mọi phương pháp, nhưng bài phải có **tối thiểu 1 phương pháp DL và 1 phương pháp không-DL** do nhóm tự xây. Hiện mọi mô hình tự xây (`src/models/`) đều không-DL; dự báo DL duy nhất (P20) là của notebook công khai, không tính là của nhóm.

## Quy tắc làm việc
- **KHÔNG BAO GIỜ tự nộp bài.** Claude chỉ chuẩn bị file + điểm dự đoán; người dùng tự nộp rồi dán điểm lại.
- Ghi dự đoán vào `logs/submissions.csv` **trước** khi nộp và theo dõi tỉ lệ đoán đúng.
- **Mỗi quyết định** (chọn/bỏ mô hình, đề xuất nộp, sửa dữ liệu, đổi kế hoạch) → thêm một mục vào `store-sales/JOURNAL.md` theo mẫu cuối file: tình huống → bằng chứng (số) → lập luận → quyết định → kết quả → bài học. Ghi rõ "tính chính xác" hay "ước đoán"; ghi cả sai lầm.
- Đo khoảng cách d trên tập test trước khi đưa ra khoảng điểm dự đoán. Holdout A/T1 không đáng tin cho thay đổi < ~0.002.

## Bài học quan trọng
- Panel mặc định là `v2` (sửa ngày cửa hàng đóng cửa). `v3` (`PANEL_VERSION=v3`) đã thử và **tệ hơn** trên LB.
- Cửa sổ backtest B phải loại cửa hàng 18 và 25 (`src/backtest.py`).
- Day-16 promo fix: chọn lọc chỉ giúp M1; M7/M7g giữ fix đầy đủ (`src/pipeline.py`).
