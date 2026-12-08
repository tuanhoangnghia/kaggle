# Bàn giao sang máy mới (cập nhật 08/12/2026, khuya)

Tài liệu này gom cách làm và kinh nghiệm để tiếp tục trên máy khác. Bộ nhớ của Claude Code nằm trong `~/.claude` của máy cũ, **không đi theo repo**, nên mọi điều cần nhớ đều chép vào đây.

- Chi tiết lập luận: `JOURNAL.md`, mục 5.x (mới nhất là 5.56).
- Log nộp bài: `logs/submissions.csv`.

## 1. Trạng thái

| | Điểm LB (RMSLE) |
|---|---|
| **Tốt nhất: `046_joint_pub3b`** (dò bảng + file công khai + mô hình tự train) | **0,35739** (dự đoán ≤ 0,35740) |
| 045_joint_pub3 | 0,35804 |
| 044_joint_pub2 | 0,35845 |
| Tự train tốt nhất (≥1 DL + ≥1 không-DL, không dò, không file công khai): `028_OWN_exact_m17x` | 0,36699 |
| Hạng 1 (08/12, nhiều đội mới tạo cùng ngày) | 0,35369 |

- Khoảng cách tới hạng 1: ~0,0037.
- Mọi dự đoán gần đây của phép ghép đều trúng tới ±0,00001. Phương pháp đáng tin, miễn là các điểm đầu vào đúng.

## 2. Cài trên máy mới

```bash
git lfs install && git lfs pull
cd store-sales
python -m venv .venv                              # Python 3.12
.venv/Scripts/python -m pip install -r requirements.txt   # Linux: .venv/bin/python
```

- **Kaggle CLI:** đặt token ở `~/.kaggle/access_token`. Token không có trong repo; lấy ở kaggle.com → Settings → API.
- **Kaggle MCP:** đây là server HTTP `https://www.kaggle.com/mcp`.
  - Token nằm trong `~/.claude.json` → `mcpServers.kaggle.headers.Authorization`.
  - Sửa file JSON xong thì Reload Window.
- **Playwright MCP:** cần để đọc điểm trên trang Code (mục 4). API và Meta Kaggle **không** có điểm notebook của cuộc thi này.
- **Encoding:** đặt `PYTHONIOENCODING=utf-8`. Chạy với `python -I` thì cần `sys.stdout.reconfigure(encoding="utf-8")` trong script.
- **Không copy `ext/meta_kaggle/`** (5 GB, đường cụt, đã cho vào `.gitignore`).
- **Thư mục bắt buộc phải có:**
  - `submissions/` (kể cả `submissions/pub2/` và `submissions/pub3/`), vì phép ghép đọc mọi file có điểm trong log.
  - `logs/`
  - `ext/pub2/` và `ext/pub3/`, để dựng lại anchor.

## 3. Phương pháp chính: ghép affine chính xác (`src/probe_groups.py fit`)

```bash
.venv/Scripts/python -I src/probe_groups.py fit <tên_file_mới> -0.3
```

**Ý tưởng:**
- Public LB chấm **toàn bộ** tập test.
- Với các file dự đoán P_i đã biết điểm S_i, MSE của mọi tổ hợp tuyến tính Σwᵢ·Pᵢ (Σw = 1) tính được **chính xác** từ S_i² và khoảng cách giữa các file: MSE(w) = wᵀS² − ½wᵀKw.
- Thêm các "nhóm dò" (một họ hàng, một ngày, một cửa hàng, hay một vector bất kỳ, mỗi nhóm cộng ε rồi nộp). Mỗi nhóm cho biết tổng sai số trên ô đó, nên ghép thêm được phần bù theo nhóm.
- Trọng số trong khoảng (−0,3; 1,5). Sai số làm tròn điểm 5 chữ số được mô phỏng Monte Carlo ±5e-6.

**Nguồn file có điểm (anchor), `fit` tự đọc hết:**
1. Các file đã nộp có `lb` trong `logs/submissions.csv`, gồm cả 34 file dò đã có điểm.
2. `logs/external_scores.csv`: 9 anchor nhúng trong notebook truong259.
3. `logs/external_scores_*.csv`:
   - `_pub2`: 23 file, gồm notebook nina2025, T127, kelde9… và 12 file đầu vào của dataset markbquant.
   - `_pub3`: 35 notebook trên trang Code.
4. File chưa có điểm (mô hình tự train `cand_*`) vẫn được dùng qua khoảng cách tới các file khác.

**Công cụ dò:**
- `probe_groups.py make <k> <tag…>` với tag là họ hàng, `D<ngày>` hoặc `S<cửa hàng>`.
- `probe_groups.py vec <k> <tên>` cho vector tuỳ ý trong `logs/probe_vectors/`.

## 4. Quy trình lấy anchor công khai (nguồn lợi lớn nhất gần đây)

Mỗi notebook công khai đã có điểm là một lần "dò" miễn phí, không tốn lượt nộp.

1. **Đọc điểm:**
   - Mở trang Code của cuộc thi, sắp theo điểm: `https://www.kaggle.com/competitions/store-sales-time-series-forecasting/code?sortBy=scoreAscending`.
   - Hover vào mục cuối danh sách để tải thêm, rồi đọc "Score: x". Lưu ở `logs/code_page_scores.csv` (hiện có 200 dòng).
   - Tải lại trang quá ~3 lần liên tiếp sẽ bị chặn tạm thời. Gọi API nội bộ của trang thì bị chặn.
2. **⚠️ Lấy đúng phiên bản (bài học 5.56):**
   - Điểm trên trang Code là **Best Score** của notebook, thường thuộc **phiên bản cũ**.
   - Trang notebook có link "Best Score 0.xxxxx **Vn**" kèm `scriptVersionId`. Đọc hàng loạt bằng Playwright (`browser_run_code_unsafe`: `page.goto`, rồi `locator('a[href*="scriptVersionId"]')`), khoảng 20 notebook mỗi lần gọi.
   - Kết quả lưu ở `logs/code_page_best_versions.csv`.
   - Tải bằng MCP `download_notebook_output` với `versionNumber=n`, `hasVersionNumber=true`. URL trả về có `kf/<id>`, chính là `scriptVersionId`, nên so được với bảng.
   - Tải file bằng `experiments/fetch_urls.sh <file "thư_mục url">`, ghi vào `ext/pub3/<owner>_<slug>/submission.csv`.
   - CLI `kaggle kernels output` hay bị giới hạn tần suất, và chỉ lấy phiên bản mới nhất. Tránh dùng.
3. **Kiểm tra rồi ghi anchor:** `.venv/Scripts/python -I experiments/pub3_build.py write`. Script này:
   - chỉ nhận CSV hợp lệ (id/sales, 28512 dòng, sales > −1);
   - loại notebook có nhiều CSV khác nhau (mơ hồ);
   - loại các cặp "cùng file nhưng khác điểm";
   - kiểm PSD từng file so với các anchor gốc;
   - lọc q: q = (S² − S_ref² − d²)/(2d²). Anchor thật có q ∈ [+0,004; +0,033]; loại nếu |q| > 0,06.
4. **Kiểm PSD chung toàn bộ anchor:** `experiments/pub3_joint_psd.py`. Trị riêng nhỏ nhất của Gram suy ra phải ≥ −3e-6.
5. **Ghép rồi xem leave-one-out:** `experiments/pub3_loo.py`. Nếu lợi tập trung vào vài file gần nhau thì **nghi ngay**: một điểm sai ở khoảng cách d nhỏ bị khuếch đại theo 1/d. Lần đầu ghép 046 cho 0,35328 giả vì chính lỗi này.
6. **Độ nhạy:** `experiments/pub_sens.py` thêm nhiễu vào điểm công khai, đổi biên trọng số, bỏ bớt từng nhóm.

## 5. Kinh nghiệm và bẫy đã gặp

- **Lệch phiên bản** (5.56): 16/30 file pub3 và kelde9 (pub2) từng sai phiên bản. Hai file bị cờ q bất thường (ellm37, trangnguyen2k6) chính là do lỗi này.
- **File output đặt tên theo điểm có thể là file trộn** (markbquant, 5.53): output là trung bình của 3 file đầu vào. Phải đọc code notebook. Dùng file đầu vào trong dataset `markbquant/store-sales-submissions`.
- **Cùng file nhưng điểm khác** (ryvhii w10/w11, biyiyuan/lauvfpitipak trước khi sửa phiên bản): bỏ cả hai. Có thể tác giả đã nộp một CSV khác trong output.
- **Bước sửa sau khi ghép làm hỏng tính chính xác:** ép 0 thêm sau phép ghép làm 032 trượt 0,00004. Không sửa file sau `fit`.
- **Meta Kaggle không có submission của cuộc thi này.** Đã thử, là đường cụt.
- **Holdout A/T1 không đáng tin cho thay đổi < ~0,002.** Hiệu chỉnh holdout→LB đánh giá quá cao kiến trúc mới.
- **Mô hình tự train mới chỉ thêm 0,00003–0,00014** vào phép ghép, trừ khi rất khác các mô hình cây. Ví dụ P20, mạng nơ-ron, d = 0,088, từng thêm nhiều.
- **Lệnh sửa hàng loạt:** sed thay mọi dòng khớp mẫu (đã suýt ghi đè mục JOURNAL khác). Pandas `to_csv` trên Windows đổi xuống dòng sang CRLF; dùng `lineterminator="\n"`.
- `submissions.csv` chỉ ghi file đã có điểm thật. File dò `probe_*` không bao giờ được coi là anchor mô hình.

## 6. Việc nên làm tiếp (theo thứ tự lợi ước tính)

1. **Nộp `probe_70…84` trước, theo đúng thứ tự số** (5 lượt/ngày; JOURNAL 5.57).
   - Các file này được chọn bằng `experiments/probe_rank.py`: lợi trên holdout sau khi trừ phần các nhóm đã dò đã nắm được.
   - Nhóm đứng đầu là đồ dùng học tập theo loại cửa hàng, CLEANING theo nửa kỳ, v.v.
   - Mỗi lô điểm về: chạy lại `fit`, rồi chạy lại `probe_rank.py`, nhưng nhớ thêm các tag `V…` đã có điểm vào `probed_masks` trong script.
   - File dò cũ `probe_35…69` chỉ lợi khoảng 0,00003 mỗi file (trừ S42), nên để sau.
2. **Thêm anchor công khai:**
   - 134 notebook trong `logs/code_page_scores.csv` chưa tải. Nhiều cái trùng điểm hoặc trùng file, nhưng vẫn nên lấy hết, ở đúng phiên bản Best Score.
   - Đọc tiếp trang Code quá 200 mục đầu.
   - Notebook có nhiều CSV output: tải hết CSV ở phiên bản Best Score để xác định file đã nộp.
   - Chưa kiểm phiên bản: xiewenwei29 (V7 không có submission.csv; đang dùng file cũ, và 044/045 vẫn trúng). kusatsu0932 V21 không có submission.csv.
3. **Quét notebook mới mỗi phiên** (`search_notebooks`, sắp theo DateRun). Nguồn mới khác xa (P20, truong259) từng cho lợi lớn nhất.
4. **Máy mạnh hơn:** train thêm mô hình **khác cấu trúc** (nơ-ron theo chuỗi, phân tầng cửa hàng × họ hàng) để có hướng mới cho phép ghép. Chạy `experiments/night_eval.py` để ước lượng trước. 18 mô hình `cand_m2x_*` đã có sẵn.

## 7. Quy tắc làm việc (từ người dùng)

- Trả lời bằng tiếng Việt.
- **Claude không bao giờ tự nộp bài.** Claude chỉ chuẩn bị file và điểm dự đoán; người dùng nộp rồi dán điểm lại.
- Ghi dự đoán vào `logs/submissions.csv` **trước** khi nộp.
- Mỗi quyết định → thêm một mục trong `JOURNAL.md` (tình huống → bằng chứng → lập luận → quyết định → kết quả → bài học). Ghi "tính chính xác" hoặc "ước đoán", và ghi cả sai lầm.
- Khi báo điểm, nói rõ đó là một mô hình, blend tự xây, hay có dò bảng/file công khai.
- Môn học yêu cầu ≥ 1 phương pháp DL và ≥ 1 phương pháp không-DL do nhóm tự xây (đã đáp ứng: M10–M22 PyTorch; M1/M7/M7g LightGBM, M12).
- Không lập kế hoạch dựa trên nhiều tài khoản Kaggle (trái luật).
