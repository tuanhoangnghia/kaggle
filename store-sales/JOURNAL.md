# Nhật ký tư duy: Store Sales – Time Series Forecasting

> Ghi lại cách nhìn vấn đề, các phương án đã cân nhắc và lý do của từng quyết định trong quá trình huấn luyện mô hình.
> Cập nhật mỗi khi có một quyết định mới (thêm mục ở phần 5, sửa các bảng ở phần 1 và 6).
> Lần cập nhật gần nhất: **2026-11-17**.

---

## Cách đọc tài liệu này

- **Điểm số** là RMSLE trên bảng xếp hạng (LB) của Kaggle. **Càng thấp càng tốt.**
- Mỗi con số đi kèm một nhãn độ tin cậy:
  - **[đo]**: điểm thật trả về từ Kaggle, hoặc số tự tính trên dữ liệu.
  - **[tính chính xác]**: suy ra bằng công thức toán học từ các điểm đã đo. Không phải phỏng đoán.
  - **[ước đoán]**: dự đoán trước khi nộp, có thể sai. Được ghi vào log **trước** khi nộp để đối chiếu sau.
- "Holdout" là phép thử trên dữ liệu quá khứ: giả vờ đang ở ngày 30/07/2017, dự báo 16 ngày tiếp theo rồi so với thực tế. Nó cho biết mô hình có ổn không trước khi tốn lượt nộp.
- "Tự xây" là mô hình tự train từ dữ liệu gốc của cuộc thi, không dùng file dự báo của người khác.

---

## 1. Tóm tắt một trang

**Mục tiêu:** vượt hạng 1 (0,36902) **chỉ bằng mô hình tự xây**.

**Hành trình điểm (chỉ mô hình tự xây):**

| Mốc | Điểm LB | Thay đổi chính |
|---|---|---|
| M1 – mô hình đầu tiên | 0,38956 [đo] | LightGBM dự báo trực tiếp 16 ngày |
| M1v2 – sửa dữ liệu | 0,37254 [đo] | Coi ngày cửa hàng đóng cửa là "không có dữ liệu" thay vì "bán 0" |
| M1sel – sửa khuyến mãi có chọn lọc | **0,37184** [đo] | Mô hình đơn tốt nhất hiện tại |
| Hỗn hợp M1sel + M7 + M7g | **0,37008** [đo] | Trộn 3 mô hình khác cấu trúc, trọng số chọn bằng holdout |
| Hạng 1 trên bảng (18/11) | 0,36856 | Còn thiếu **0,0015** (mốc cũ 0,36902 đã bị vượt) |

**Ba quyết định tạo ra nhiều giá trị nhất:**
1. **Điều tra khi dự đoán sai** thay vì bỏ qua (mục 5.6). Phát hiện lỗi dữ liệu ở 2 cửa hàng, giúp mô hình tốt lên **0,017**, lớn hơn mọi cải tiến khác cộng lại.
2. **Chọn mô hình theo "độ khác biệt" chứ không chỉ theo điểm** (mục 5.8). Hai mô hình giỏi nhưng sai giống nhau thì trộn vô ích; mô hình hơi kém nhưng sai khác kiểu thì trộn rất có lợi.
3. **Dùng một công thức tính chính xác điểm của hỗn hợp** (mục 3). Biết trước một bài nộp có đáng hay không, nên không phí lượt nộp (giới hạn 5 lượt/ngày).

---

## 2. Bài toán

- Dự báo doanh số 16 ngày (16–31/08/2017) cho **1.782 chuỗi** = 54 cửa hàng × 33 nhóm hàng của chuỗi siêu thị Favorita (Ecuador).
- Dữ liệu: doanh số hằng ngày 2013–2017, số mặt hàng khuyến mãi, ngày lễ, giá dầu, thông tin cửa hàng.
- Chấm điểm: RMSLE, tức sai số tính trên log(doanh số + 1). Sai lệch theo **tỉ lệ** quan trọng hơn sai lệch tuyệt đối, nên nhóm bán ít (vài món/ngày) đóng góp sai số ngang nhóm bán nhiều.
- Ràng buộc: **5 lượt nộp/ngày**; bảng xếp hạng chấm trên toàn bộ tập test.

---

## 3. Công cụ và nguyên tắc làm việc

### 3.1 Công thức điểm của hỗn hợp
Với các bài đã có điểm LB `s_i` và khoảng cách giữa chúng `D_ij` (tính được tại máy), điểm của mọi hỗn hợp có trọng số `w` là:

```
MSE(hỗn hợp) = Σ w_i·s_i²  −  ½·Σ_i Σ_j w_i·w_j·D_ij²
```

Đây là đẳng thức đại số, không phải xấp xỉ. Hệ quả thực tế:
- Biết **trước khi nộp** một hỗn hợp sẽ được bao nhiêu điểm.
- Biết một mô hình mới **cần đạt điểm bao nhiêu** để có ích. Đại lượng `d` (khoảng cách tới hỗn hợp hiện tại) quyết định phần lớn lợi ích: `d` càng lớn, mô hình càng được phép kém mà vẫn có ích.

Kiểm chứng: B0 dự đoán 0,379297, LB trả **0,37930**; B1 dự đoán 0,37447, LB trả **0,37447**.

### 3.2 Kỷ luật đo lường
- **Ghi dự đoán trước khi nộp** vào `logs/submissions.csv`, để đếm xem mình đoán đúng bao nhiêu lần (bảng ở phần 6).
- **Mọi lượt nộp đều được người phụ trách duyệt trước.**
- **Không dò đáp án bằng bảng xếp hạng.** Không cộng/trừ hằng số rồi nộp thử, không dò giá trị từng chuỗi. Bảng xếp hạng chỉ dùng để đo mô hình thật.
- Mỗi thay đổi phải được kiểm trên holdout (4 cửa sổ quá khứ) trước khi tốn lượt nộp.

---

## 4. Bản đồ các mô hình

| Mô hình | Ý tưởng | Holdout A | LB | Số phận |
|---|---|---|---|---|
| M1 / M1v2 / M1sel | LightGBM dự báo trực tiếp cả 16 ngày, 61 đặc trưng | 0,388 | 0,38956 → 0,37254 → **0,37184** | Mô hình chính |
| M1b | LightGBM, mỗi ngày dự báo bằng dữ liệu đúng 16 ngày trước | 0,401 | 0,41423 | Loại |
| M2 | Hồi quy ridge theo nhóm hàng | 0,418 | không nộp | Loại: công thức cho trọng số 0 |
| M4 | M1 nhưng tách riêng từng nhóm hàng | 0,396 | không nộp | Loại: quá giống M1 |
| M6 | CatBoost trên đặc trưng của M1 | 0,394 | không nộp | Loại: quá giống M1 |
| **M7** | LightGBM đệ quy (dự báo từng ngày, dùng kết quả hôm trước), mỗi nhóm hàng một mô hình | 0,395 | 0,37653 | Trong hỗn hợp |
| **M7g** | Như M7 nhưng một mô hình chung cho 33 nhóm hàng | 0,393 | 0,37344 | Trong hỗn hợp |
| M7s | Như M7 nhưng mỗi cửa hàng một mô hình | 0,420 | không nộp | Loại: kém |
| M7r | M7g nhưng dự báo phần chênh so với trung bình 7 ngày | 0,397 | không nộp | Loại: lợi không rõ |

---

## 5. Nhật ký quyết định

Mỗi mục theo cùng một khung: **Tình huống → Quan sát → Suy luận → Quyết định → Kết quả → Bài học.**

---

### 5.1 Bắt đầu bằng một bài nộp "biết trước đáp án"
**Thời điểm:** 16/11, lượt nộp đầu tiên.

- **Tình huống:** có sẵn các file dự báo công khai với điểm đã biết, và một công thức tính điểm hỗn hợp chưa từng được kiểm chứng.
- **Suy luận:** nếu công thức đúng, nó sẽ là công cụ ra quyết định chính cho cả dự án, nên phải kiểm nó trước tiên. Cách rẻ nhất: trộn 2 file có điểm đã biết, so điểm dự đoán với điểm thật.
- **Quyết định:** nộp B0 = 60% file 0.37982 + 40% file 0.38040.
- **Kết quả:** dự đoán 0,379297; LB **0,37930** [đo]. Khớp.
- **Bài học:** từ đây, mọi số "[tính chính xác]" đều đáng tin.

---

### 5.2 Kiểm tra giả thuyết "đột biến khuyến mãi ngày 16/08"
- **Quan sát [đo]:** ngày 16/08/2017 có 30.539 mặt hàng khuyến mãi, gấp **1,86 lần** các thứ Tư lân cận. Nhóm đồ dùng học tập được dự báo bán gấp ~2,4 lần ngày 23/08. Hai người khác trên diễn đàn báo cùng hiện tượng.
- **Suy luận:** nhiều khả năng đây là lỗi nhập liệu của ban tổ chức. Mô hình tin vào số khuyến mãi nên dự báo vọt lên sai.
- **Quyết định:** nộp B0 với dự báo ngày 16 thay bằng dự báo ngày 23 của cùng chuỗi.
- **Kết quả:** **0,37511** [đo], tốt hơn 0,0042. Giả thuyết đúng.

---

### 5.3 Không dừng ở "tốt hơn", hỏi tiếp "tốt hơn ở đâu"
- **Suy luận:** sửa đồng loạt cả 33 nhóm hàng là thô. Có thể đột biến là giả ở vài nhóm nhưng là thật ở nhóm khác.
- **Quyết định:** nộp 2 bài "lai", chỉ sửa đồ dùng học tập (S2a) và chỉ sửa 7 nhóm có khuyến mãi tăng mạnh (S2b). Nhóm còn lại suy ra bằng phép trừ.
- **Kết quả [tính chính xác từ 3 điểm đo]:**

| Khối | Sửa có lợi? |
|---|---|
| Đồ dùng học tập | Có lợi lớn |
| 7 nhóm khuyến mãi tăng mạnh | Có lợi |
| **25 nhóm còn lại** | **Có hại**: đột biến ở đây là thật |

- **Bài học:** một bản sửa "trung bình là tốt" có thể che một phần gây hại. Kiến thức này về sau được dùng lại cho mô hình tự xây (mục 5.11).

---

### 5.4 Mô hình tự xây đầu tiên (M1) và một lần lệch quy trình
- **Quyết định:** xây M1 theo kiến trúc direct multi-horizon từ một notebook công khai: tự viết code, mỗi dòng dữ liệu là (chuỗi, ngày cắt, số ngày dự báo tới).
- **Kết quả:** holdout A 0,392 (1 seed). LB **0,38956** [đo].
- **Tự nhận lỗi:** kế hoạch yêu cầu holdout A ≤ 0,390 và đủ 4 cửa sổ backtest trước khi nộp. Tôi nộp khi mới đo 1 cửa sổ với 1 seed. Kết quả vẫn dùng được, nhưng đó là lệch kỷ luật. Sau đó đã bổ sung đủ 4 cửa sổ.

---

### 5.5 Mô hình ridge (M2): khi đặc tả không tái lập được
- **Quan sát [đo]:** theo đúng đặc tả (224 ngày, phạt 30), holdout A = **0,544**, tệ hơn cả cách đơn giản nhất là lấy trung bình cùng thứ (0,529).
- **Suy luận:** 224 ngày quá dài cho một mô hình không có xu hướng; mức doanh số đã thay đổi trong khoảng đó. Thử: rút ngắn cửa sổ, thêm xu hướng, đánh trọng số giảm dần theo thời gian.
- **Kết quả:** 112 ngày + trọng số giảm dần (bán chu kỳ 28 ngày) → trung bình 4 cửa sổ 0,4025, ngang số nguồn công bố. Thêm xu hướng không giúp.
- **Quyết định: không nộp.** Công thức cho thấy với điểm cỡ 0,40, trọng số tối ưu của M2 trong hỗn hợp là **0**, dù nó rất khác các mô hình kia.
- **Bài học:** khác biệt chỉ có giá trị khi mô hình đủ tốt.

---

### 5.6 Bước ngoặt: dự đoán sai, và điều tra vì sao
- **Tình huống:** M1b có holdout A 0,401. Tôi ước đoán LB **0,400 ± 0,006**. Thực tế: **0,41423** [đo]. Sai rõ.
- **Suy luận:** sai lệch lớn giữa holdout và LB nghĩa là tập test có điều gì đó mà holdout không có. Không nên bỏ qua.
- **Điều tra:**
  1. So M1b với M1 trên test theo từng nhóm hàng: chênh nhiều bất thường ở PRODUCE (rau quả), một nhóm thường dễ đoán.
  2. Theo từng cửa hàng: **cửa hàng 25 và 18** bị dự báo sập (ví dụ cửa hàng 25: mức gần đây 7,52, dự báo 5,16 trong thang log).
  3. Xem lịch sử: năm 2016 cửa hàng 18 **đóng cửa** từ giữa tháng 8 đến hết tháng 11, cửa hàng 25 đóng tháng 9–10.
  4. Cơ chế: các đặc trưng "cùng kỳ năm trước" thấy số 0, nên mô hình học rằng hai cửa hàng này sập vào cuối tháng 8.
  5. Đo mức ảnh hưởng: **48%** độ khác biệt giữa M1 và hỗn hợp nằm ở đúng 2 cửa hàng này.
- **Vì sao holdout không phát hiện:** ở các cửa sổ holdout, "cùng kỳ năm trước" là lúc cửa hàng vẫn mở.
- **Quyết định:** quy tắc chung là ngày nào tổng doanh số cả cửa hàng bằng 0 thì coi là **đóng cửa = không có dữ liệu**, thay vì "bán 0". Áp cho toàn bộ dữ liệu (7.066 ngày-cửa-hàng), không chỉnh riêng cho 2 cửa hàng này.
- **Kết quả:** M1v2 = **0,37254** [đo], tốt hơn M1 **0,017**. Đây là cải tiến lớn nhất của dự án.
- **Bài học:**
  - Một dự đoán sai là thông tin quý, không phải điều đáng giấu.
  - "Khác biệt" giữa các mô hình cần được kiểm tra nguồn gốc. Một nửa sự khác biệt của M1 hoá ra là lỗi.

---

### 5.7 Làm rõ mục tiêu: chỉ mô hình tự xây
- **Tình huống:** hỗn hợp tốt nhất lúc đó (0,36962) có 43% là file công khai của người khác.
- **Quyết định (người phụ trách):** mục tiêu là vượt top 1 bằng **mô hình tự xây**. Bỏ mọi file công khai khỏi hỗn hợp. Vẫn được dùng ý tưởng công khai (ví dụ hiện tượng ngày 16/08).
- **Hệ quả:** mốc thật lùi về **0,37243** (M1v2 + 5% M1b). Khoảng cách tới top 1 là 0,0034.
- **Bài học:** phải thống nhất mục tiêu sớm. Một con số đẹp mà không đúng định nghĩa thì không có giá trị báo cáo.

---

### 5.8 Chọn hướng: cần mô hình "sai khác kiểu", không chỉ "giỏi hơn"
- **Quan sát [tính chính xác]:** muốn vượt 0,36902, cần một mô hình mới đạt khoảng LB 0,378 **và** khác M1v2 ít nhất 0,12, hoặc LB 0,372 và khác ≥ 0,09.
- **Suy luận:** mô hình dùng chung bộ đặc trưng với M1 sẽ sai giống M1. Cần một **cấu trúc khác hẳn**. Ứng viên: mô hình đệ quy (dự báo từng ngày một, dùng dự báo hôm trước làm đầu vào cho hôm sau), vì đó là một cách nhìn chuỗi thời gian khác.
- **Kết quả đo:**

| Mô hình | Cấu trúc | Khác M1v2 (d) | Quyết định |
|---|---|---|---|
| M6 CatBoost | cùng đặc trưng M1 | 0,063 | không nộp |
| M4 theo nhóm hàng | cùng đặc trưng M1 | 0,075 | không nộp |
| **M7 đệ quy** | **khác hẳn** | **0,100** | **nộp** |

- **Kết quả:** M7 đạt **0,37653** [đo], kém M1v2 khi đứng riêng, nhưng trộn với M1v2 cho **0,3709**, tốt hơn cả hai.
- **Bài học:** đúng như lý thuyết, giá trị đến từ cấu trúc khác, không đến từ việc đổi thuật toán trên cùng dữ liệu.

---

### 5.9 Khai thác tiếp họ đệ quy, và biết khi nào dừng
- **Thử 3 biến thể** (mỗi lần chạy holdout chỉ ~1–2 phút):

| Biến thể | Holdout A / T1 | Kết luận |
|---|---|---|
| **M7g**: một mô hình chung cho 33 nhóm | **0,393 / 0,391** | Tốt hơn M7, nộp: LB **0,37344** [đo] |
| M7s: mỗi cửa hàng một mô hình | 0,420 / 0,424 | Quá ít dữ liệu mỗi mô hình, loại |
| M7r: dự báo phần chênh so với trung bình 7 ngày | 0,397 / 0,391 | Thêm vào hỗn hợp lợi ≈ 0, loại |

- **Bài học:** các biến thể gần nhau cho lợi ích giảm dần. Khi một hướng chỉ còn cho ~0,0003 mỗi bước thì nên tìm hướng khác.

---

### 5.10 Minh bạch về trọng số trộn
- **Câu hỏi đặt ra:** trọng số trộn được chọn từ điểm LB, như vậy có phải "dựa vào đáp án" không?
- **Kiểm tra [tính chính xác]:** chọn trọng số **chỉ bằng holdout** (không nhìn LB) rồi tính điểm:

| Cách chọn trọng số | Điểm hỗn hợp M1v2 + M7 |
|---|---|
| Từ holdout | 0,37091 |
| Từ LB | 0,37088 |

- **Quyết định:** báo cáo con số chọn bằng holdout. Kết quả gần như không phụ thuộc LB (chênh 0,00003).

---

### 5.11 Áp lại bài học ngày 16/08 cho mô hình tự xây
- **Suy luận:** mục 5.3 cho thấy sửa khuyến mãi ngày 16 có hại cho 25 nhóm hàng. Mô hình tự xây vẫn đang sửa cho cả 33 nhóm. Holdout **không đo được** điều này, vì đột biến chỉ có trong test, nên phải đo bằng một lượt nộp.
- **Quyết định:** M1sel chỉ sửa khuyến mãi cho 8 nhóm đã được chứng minh có lợi. Ước đoán ghi trước: 0,3718–0,3727.
- **Kết quả:** **0,37184** [đo], tốt hơn M1v2 0,0007, đúng khoảng dự đoán.
- **Hỗn hợp mới [tính chính xác]:** 0,6 × M1sel + 0,2 × M7 + 0,2 × M7g = **0,37008**.

---

### 5.12 Tìm thêm lỗi dữ liệu, và chấp nhận khi không còn
- **Suy luận:** lỗi cửa hàng đóng cửa mang lại nhiều nhất, vậy có lỗi tương tự ở cấp chuỗi không?
- **Kết quả [đo]:** chỉ 3 chuỗi có "năm trước bằng 0 nhưng hiện đang bán", 7 chuỗi từng ngừng bán ≥ 28 ngày. Không đáng kể.
- **Kiểm tra lệch hệ thống:** holdout A lệch +0,024, T1 lệch −0,011, ngược chiều nhau. Không có lệch ổn định để sửa.
- **Phân tích sai số còn lại:** trải đều trên các nhóm bán ít (đồ dùng học tập, đồ lót, GROCERY II…, mỗi nhóm 5–9%). Phần lớn là nhiễu ngẫu nhiên khi số bán nhỏ.
- **Bài học:** biết khi nào một hướng đã cạn cũng là một kết luận có giá trị. Nó cho biết nên đầu tư công sức vào đâu tiếp theo.

---

### 5.13 Giữ lượt nộp cuối ngày
- **Tình huống:** còn 1 lượt. Hai lựa chọn: hỗn hợp có điểm biết chính xác (0,37008), hoặc hỗn hợp nhất quán hơn (cả 3 mô hình dùng bản sửa có chọn lọc), ước đoán 0,3696–0,3701.
- **Quyết định (người phụ trách):** chưa nộp. Để dành cho ngày hôm sau, khi có 5 lượt mới.

---

### 5.14 Mốc hạng 1 dịch chuyển, lập lại kế hoạch ngày 18/11
**Thời điểm:** 18/11, 14:52.

- **Tình huống:** đầu ngày mới, kiểm tra lại bảng xếp hạng trước khi lập kế hoạch.
- **Quan sát [đo]:**
  - Hạng 1 giờ là **0,36856** (Japan OpenData Lab), hạng 2 là 0,36869, cả hai nộp sáng 18/11. Mốc cũ 0,36902 rơi xuống hạng 3.
  - Lượt cuối ngày 17/11 đã được một thành viên dùng để nộp lại `submit1.csv` (đã có điểm từ trước). Đây là lần thứ ba file này được nộp.
- **Suy luận:**
  - Khoảng cách tăng từ 0,0011 lên **0,0015**. Mục tiêu là một đích đang di chuyển: các đội khác cũng đang cải thiện, nên cần biên an toàn.
  - Hỗn hợp nhất quán (cả 3 mô hình dùng bản sửa có chọn lọc) vẫn là ứng viên tốt nhất có sẵn để đo ngay. Nhưng kể cả khi nó trúng mức tốt nhất của khoảng ước đoán (0,3696), vẫn **chưa đủ** vượt 0,36856.
  - Vì vậy phần lớn công sức hôm nay phải dành cho **mô hình mới**, không phải trộn lại cái đã có.
- **Quyết định:** nộp hỗn hợp nhất quán làm lượt 1 để đo (cần duyệt). Song song, xây 3 hướng: thêm seed, M1 với đặc trưng của M7, và một họ mô hình mới. Đề nghị team thống nhất: chỉ nộp bài mới, không nộp lại file đã có điểm.
- **Dự đoán ghi trước:** hỗn hợp `009_OWN4_allsel_holdoutw` LB **0,3696–0,3701** [ước đoán].

---

### 5.15 Phân biệt "một mô hình" và "mô hình trộn"; đóng gói thành một pipeline
**Thời điểm:** 18/11, ~15:00.

- **Câu hỏi đặt ra:** bài `009_OWN4` là mô hình trộn hay một mô hình train một lần ra kết quả?
- **Trả lời:** là **trộn 3 mô hình tự train** (0,6 M1sel + 0,2 M7sel + 0,2 M7gsel). Một mô hình đơn tốt nhất là M1sel = 0,37184.
- **Suy luận:** khi báo cáo, hai con số này phải được tách rõ. Để kết quả trộn tái lập được bằng một lệnh, đóng gói toàn bộ quá trình (sửa dữ liệu → train 3 mô hình → trộn với trọng số cố định chọn từ holdout) vào một script.
- **Quyết định:** tạo `src/pipeline.py`. Chạy một lệnh là ra file nộp `submissions/pipeline_own.csv`. Song song, tiếp tục xây **M1x** (M1 với đặc trưng của M7) để nâng điểm của mô hình đơn.

---

### 5.16 Kiểm tra luật: trộn mô hình có được phép không?
**Thời điểm:** 18/11, ~15:10.

- **Câu hỏi đặt ra:** trộn nhiều mô hình có phạm luật cuộc thi không, và người chấm (giáo viên) có chấp nhận không?
- **Kiểm tra [đo]:** đọc toàn văn luật của cuộc thi trên Kaggle. Luật **không cấm** trộn mô hình. Các điều cấm là: nhiều tài khoản cho một người; chia sẻ code/dữ liệu riêng tư giữa các đội khác nhau (trừ khi đã gộp team); gán nhãn bằng tay; gian lận; dữ liệu ngoài không công khai.
- **Đối chiếu với dự án:**
  - Trộn mô hình tự train: được phép, là kỹ thuật chuẩn. Bản thân LightGBM đã là tổ hợp hàng trăm cây, M1sel đã là trung bình 3 seed.

  - Hai "vùng xám" cần công khai khi báo cáo: (1) trọng số trộn chọn bằng holdout, không bằng LB (mục 5.10); (2) danh sách 8 nhóm hàng sửa khuyến mãi ngày 16 rút ra từ các lượt nộp thử (mục 5.3).
- **Quyết định:** báo cáo tách bạch hai con số: **một mô hình** (M1sel) và **trộn mô hình tự train**. Việc giáo viên có chấp nhận hay không do quy định của lớp, cần hỏi trực tiếp; không suy đoán thay.

---

### 5.17 Sửa khuyến mãi có chọn lọc không giúp mô hình đệ quy
**Thời điểm:** 18/11, ~15:15.

- **Dự đoán ghi trước:** hỗn hợp `009_OWN4` (0,6 M1sel + 0,2 M7sel + 0,2 M7gsel) LB 0,3696–0,3701 [ước đoán].
- **Kết quả [đo]:** **0,37015**, trượt nhẹ (tệ hơn mép trên 0,00005).
- **Suy luận:** hỗn hợp tương ứng dùng M7/M7g bản gốc (sửa khuyến mãi cho cả 33 nhóm) được **0,37008** [tính chính xác]. Vậy bản sửa có chọn lọc giúp M1 (−0,0007, mục 5.11) nhưng **không giúp** hai mô hình đệ quy. Giả thuyết: ở mô hình đệ quy, dự báo ngày 16 trở thành đầu vào (lag) cho các ngày sau, nên đột biến ngày 16 ảnh hưởng theo cách khác so với mô hình dự báo trực tiếp.
- **Quyết định:** giữ M7 và M7g bản gốc. Hỗn hợp tự train tốt nhất vẫn là `008_OWN3` = 0,37008. Cập nhật `src/pipeline.py` theo.
- **Bài học:** một thay đổi có lợi cho mô hình này không tự động có lợi cho mô hình khác. Phải đo riêng cho từng loại.

---

### 5.18 Thêm đặc trưng của M7 vào M1 (M1x): không cải thiện, không nộp
**Thời điểm:** 18/11, ~15:40.

- **Suy luận ban đầu:** M7 dùng lag gần (1–21 ngày) và khuyến mãi quanh ngày đích. Nếu đưa các đặc trưng này vào M1, một mô hình đơn có thể mạnh lên. Đây là hướng phù hợp nếu người chấm chỉ nhận một mô hình.
- **Quan sát [đo]:**

| | Holdout A | Holdout T1 |
|---|---|---|
| M1 (61 đặc trưng) | 0,3880 | 0,3848 |
| M1x (86 đặc trưng) | 0,3898 | 0,3846 |

- **Suy luận:** hai cửa sổ cho kết luận ngược nhau, và M1x gần như trùng M1 (d = 0,03–0,04). Lý do có thể: M1 đã có thông tin gần tương đương (trung bình 3/7/14 ngày, giá trị cuối); các lag thô chủ yếu thêm nhiễu. Khác biệt của M7 đến từ **cách dự báo đệ quy**, không phải từ đặc trưng.
- **Quyết định:** không dùng M1x, không tốn lượt nộp.
- **Bài học:** sức mạnh của một mô hình nằm ở cấu trúc của nó; chép đặc trưng sang mô hình khác cấu trúc không mang theo được ưu điểm đó.

---

### 5.19 Tăng số seed: lợi nhỏ nhưng chắc, và nhìn thẳng vào khoảng cách còn lại
**Thời điểm:** 18/11, ~15:50.

- **Quan sát [đo]:** M1 trên holdout A: 3 seed 0,38800; 8 seed 0,38782, tốt hơn **0,00018**.
- **Suy luận:**
  - Trung bình nhiều seed làm giảm phần sai số do ngẫu nhiên khi train. Lợi nhỏ nhưng gần như không có rủi ro, và chỉ tốn máy (~20 phút).
  - Nhưng khoảng cách tới hạng 1 là **0,0015**, còn mỗi cải tiến kiểu này chỉ cho ~0,0001–0,0003. Cộng hết các cải tiến nhỏ đang có cũng **khó đủ**.
- **Quyết định:** train thêm 5 seed cho M1sel và M7g trên test (đang chạy). Đồng thời đề xuất chuyển trọng tâm sang các hướng có thể cho lợi lớn hơn: mô hình riêng cho nhóm đồ dùng học tập, đưa dữ liệu lượt giao dịch (`transactions.csv`, chưa dùng) vào mô hình, và một cấu trúc dự báo khác (mỗi horizon một mô hình).
- **Bài học:** cần phân biệt "cải tiến chắc chắn nhưng nhỏ" với "cải tiến đủ lớn để đạt mục tiêu"; làm cái thứ nhất không thay được việc tìm cái thứ hai.

---

### 5.20 Mô hình riêng cho đồ dùng học tập: kiểm nhanh, loại
**Thời điểm:** 18/11, ~16:00.

- **Suy luận ban đầu:** nhóm SCHOOL AND OFFICE SUPPLIES chiếm 9% sai số của hỗn hợp và đang vào mùa tựu trường. Kế hoạch ban đầu (mục 5.7 của plan) đề xuất một mô hình riêng.
- **Kiểm tra [đo]:** RMSLE riêng nhóm này trên holdout A / T1: hỗn hợp hiện tại **0,672 / 0,669**; trung bình 7 ngày 1,683 / 1,652; trung bình 7 ngày + hình dạng mùa năm trước 1,287 / 1,436.
- **Suy luận:** mô hình chung đã học được mùa vụ tốt hơn hẳn các cách đơn giản. Phần sai số còn lại là nhiễu của số bán nhỏ.
- **Quyết định:** loại hướng này. Chỉ tốn ~1 phút tính toán, không tốn lượt nộp.
- **Bài học:** kiểm tra giả thuyết bằng phép thử rẻ nhất trước khi đầu tư xây mô hình.

---

### 5.21 Học từ dữ liệu gần đây (M5) và 8 seed: một hướng loại, một hướng giữ
**Thời điểm:** 18/11, ~16:40.

- **M5 [đo]:** direct LightGBM chỉ học từ 09/2016, ngày cắt cách 2 ngày, mẫu gần được đánh trọng số cao hơn; hai hàm mất mát L2 và Huber. Holdout A/T1: L2 0,398 / 0,405; Huber 0,401 / 0,404. Thêm vào hỗn hợp: trọng số tối ưu = **0** trên cả hai cửa sổ.
- **Suy luận:** bỏ dữ liệu 2015–2016 làm mất thông tin mùa vụ năm trước, mà thông tin đó quan trọng cho tháng 8 (mùa tựu trường). Khác biệt (d ≈ 0,10) có, nhưng mô hình quá yếu nên không có ích.
- **8 seed [đo]:** đã tạo bản 8 seed của M1sel và M7g; hỗn hợp `010_OWN5_8seeds` khác `008_OWN3` d = 0,009, lợi dự kiến ~0,0001 [ước đoán].
- **Quyết định:** loại M5. Giữ bản 8 seed làm ứng viên cuối ngày.
- **Nhìn lại cả ngày 18/11:** đã thử 5 hướng (bản sửa có chọn lọc cho mô hình đệ quy, M1x, mô hình riêng đồ dùng học tập, M5, thêm seed); chỉ thêm seed có lợi, và lợi rất nhỏ. Các hướng cải tiến quanh LightGBM với bộ dữ liệu hiện tại gần như đã cạn. Muốn thu hẹp 0,0015 còn lại cần một **họ mô hình khác hẳn** (ví dụ mạng nơ-ron, hoặc dự báo theo tầng tổng cửa hàng → tỉ trọng nhóm hàng), với chi phí và độ bất định cao hơn nhiều.

---

### 5.22 Quyết định dừng và chốt kết quả
**Thời điểm:** 18/11, ~16:45.

- **Tình huống:** điểm tự train ~0,3700; hạng 1 là 0,36856; 5 hướng thử trong ngày chỉ một hướng có lợi nhỏ.
- **Các phương án đã cân nhắc:** (1) dự báo phân tầng (tổng cửa hàng × tỉ trọng nhóm hàng), ~1–2 giờ, không chắc có lợi; (2) mạng nơ-ron, ~3–5 giờ, rủi ro cao; (3) dừng và chốt.
- **Quyết định (người phụ trách):** **dừng, chốt kết quả.**
- **Bài nộp chốt:** `010_OWN5_8seeds.csv` = pipeline cuối (`src/pipeline.py`): 0,6 × M1sel (8 seed) + 0,2 × M7 + 0,2 × M7g (8 seed), trọng số chọn bằng holdout. Dự đoán ghi trước: **0,3699–0,3701** [ước đoán]. Nộp từ tài khoản trong team.

---

### 5.23 Mở lại mục tiêu khi hạng 1 đã đi xa
**Thời điểm:** 24/11, ~12:00.

- **Tình huống:** người phụ trách yêu cầu tiếp tục: "hãy vượt top 1".
- **Quan sát [đo]:**
  - Hạng 1 giờ là **0,36611** (18/11: 0,36856). Khoảng cách từ 0,37008 tăng lên **0,0040**.
  - Ba đội đầu đều mang tên biến thể của "amoogle". Hơn 10 đội tên ngẫu nhiên nộp điểm 0,3674–0,3678 trong cùng một giờ sáng 24/11.
  - Notebook công khai tốt nhất vẫn chỉ ~0,379. Không có thảo luận nào giải thích mức 0,366.
- **Suy luận:** không biết cách các đội đó đạt điểm. Có thể là một ý tưởng thật chưa công khai, cũng có thể là cách mình không theo (dò đáp án qua LB, nhiều tài khoản). Với cách làm hợp lệ, 0,004 là khoảng cách rất lớn, gấp ~2 lần toàn bộ lợi ích của việc trộn M7 + M7g.
- **Quyết định:** tiếp tục, ưu tiên các phép thử rẻ trước. Tìm ý tưởng mới từ thảo luận công khai (được phép theo quy tắc của dự án).

### 5.24 Ba phép thử rẻ: trọng số theo horizon/mức doanh số, mô hình phân tầng
**Thời điểm:** 24/11, ~12:30.

- **Trọng số trộn theo số ngày dự báo hoặc theo mức doanh số [đo]:** kể cả khi chọn trọng số tối ưu ngay trên dữ liệu kiểm tra, lợi chỉ 0,0003–0,0007, và hai cửa sổ cho trọng số trái ngược nhau, tức là khớp nhiễu. **Loại.**
- **M8, dự báo phân tầng** (dự báo tổng 54 cửa hàng rồi chia theo tỉ trọng nhóm hàng) **[đo]:** holdout 0,49–0,51; trọng số khi trộn = 0. Tỉ trọng của nhóm bán ít quá nhiễu, mà RMSLE lại phạt nặng chính các nhóm đó. **Loại.**
- **Bài học:** "khác biệt" chỉ có giá trị khi mô hình đủ tốt. M8 khác rất nhiều (d = 0,26–0,34) nhưng vô dụng.

### 5.25 Hai ý tưởng làm sạch dữ liệu từ diễn đàn
**Thời điểm:** 24/11, ~12:20.

- **Nguồn [nguồn]:** bài của Marvin O (28/10): (1) quy tắc ép 0 sau 21 ngày không bán có hại, 365 ngày an toàn hơn; (2) ngày cấm bán rượu khi bầu cử 2017 tạo ra doanh số 0 giả.
- **Kiểm tra [đo]:** có 529 ngày-nhóm-hàng mà **cả nước** không bán một nhóm hàng, trong khi bình thường nhóm đó vẫn bán. Gồm các khối mất dữ liệu tháng 2/2014 (6 nhóm cùng lúc), một số ngày năm 2015, LIQUOR vào Chủ nhật tới đầu 2016 và ngày bầu cử 2017.
- **Suy luận:** đây cùng loại lỗi với cửa hàng đóng cửa (mục 5.6): số 0 do thiếu ghi nhận, không phải không có nhu cầu. Mô hình học từ 2015, đặc trưng nhìn ngược về 2014, nên bị ảnh hưởng trực tiếp.
- **Quyết định:** tạo bảng dữ liệu v3 (= v2 + các ngày đó thành NaN). Đo trên holdout: v2 so với v3, và quy tắc ép 0 21 ngày / 365 ngày / không ép. Đang chạy.

- **Kết quả [đo] (24/11 ~13:40).** Hỗn hợp 0,6 M1 + 0,2 M7 + 0,2 M7g, chấm cùng dữ liệu thật v2:

| Bảng dữ liệu, quy tắc ép 0 | A (30/07) | T1 (25/07) |
|---|---|---|
| v2, 21 ngày (cách của 008_OWN3) | 0,38549 | 0,38383 |
| v2, 365 ngày | 0,37843 | 0,38296 |
| v2, không ép | 0,37904 | 0,38312 |
| **v3, 365 ngày** | **0,37834** | **0,38210** |

  - Quy tắc 365 ngày tốt hơn ở **cả hai cửa sổ**: A −0,0071, T1 −0,0009 (v2).
  - Lý do: mùa tựu trường (vùng Sierra khai giảng tháng 9) làm sống lại các chuỗi đã ngừng bán vài tuần, như đồ dùng học tập, sách, đồ gia dụng. Quy tắc 21 ngày ép những chuỗi này về 0 nên sai đúng vào lúc chúng bán lại.
  - **Sửa một sai sót cũ:** trong PLAN tôi từng tính quy tắc ép 0 chỉ ảnh hưởng "tối đa 0,0005". Con số đó tính sai. Ở cửa sổ A, quy tắc này làm mất ~0,007.
  - v3 giúp M1 ở cả hai cửa sổ (−0,0009 / −0,0008). Với M7 và M7g, kết quả lẫn lộn, nhưng hỗn hợp v3 vẫn tốt hơn v2 ở cả hai cửa sổ.
- **Quyết định:** dùng **v3 + quy tắc 365 ngày** cho cả 3 mô hình, giữ nguyên trọng số 0,6/0,2/0,2. Chạy lại 3 mô hình trên test (8 seed cho M1sel và M7g) rồi tạo file 011. Chưa nộp; phải hỏi người dùng trước.
- **Bài học:** một con số "ảnh hưởng nhỏ" trong kế hoạch phải được đo lại, không thừa hưởng từ kế hoạch. Lợi ích lớn nhất của đợt này nằm ở chỗ tôi từng cho là không đáng kiểm.

### 5.26 File 011 và sửa lại ước đoán của chính mình
**Thời điểm:** 24/11, ~15:00.

- **Tình huống:** đã chạy xong 3 mô hình trên test (v3, 8 seed cho M1sel và M7g). Tạo file `011_OWN6_v3_zr365.csv`.
- **Quan sát [đo]:** khoảng cách tới 008_OWN3 (0,37008) là d = **0,0283**. Ở cửa sổ A, khoảng cách tương ứng là 0,087; ở T1 là 0,039. Trên test, quy tắc mới chỉ làm sống lại 62 chuỗi, và các chuỗi đó được dự báo doanh số nhỏ.
- **Suy luận:** ở cửa sổ A, lợi ích lớn vì ngày cắt 30/07 rơi **trước** mùa tựu trường: đồ dùng học tập lúc đó còn "chết", mô hình dự báo chúng bật lên và đúng. Ngày cắt của test là 15/08, khi các chuỗi này đã bán lại, nên quy tắc 21 ngày vốn không ép chúng về 0. Phần lợi lớn của A **không lặp lại trên test**.
  - Trên holdout, tỉ lệ "lợi MSE / d²" là 0,72 (A) và 0,85 (T1). Dùng công thức trộn với d = 0,0283: tỉ lệ 0,72–0,85 cho 0,3693–0,3692; tỉ lệ 0,3 cho 0,3698. **Mức tốt nhất có thể (tỉ lệ 1) là 0,3690.**
- **Quyết định:** sửa ước đoán từ "0,363–0,369" thành **0,3690–0,3698 (trung tâm 0,3693)**. Đã ghi trước vào log (S12). File này **không đủ để vượt hạng 1 (0,36611)**; chỉ tốt hơn 008_OWN3 khoảng 0,0008.
- **Bài học:** ước đoán trước đó lấy lợi ích của holdout áp thẳng cho test, mà không kiểm xem test có cùng tình huống hay không. Đo khoảng cách d trên test trước rồi mới ước đoán thì khoảng đoán hẹp và đúng hơn nhiều. Từ nay: **luôn đo d trước khi nêu khoảng điểm.**

### 5.27 File 011 kém hơn: holdout không phân biệt được thay đổi nhỏ
**Thời điểm:** 24/11, ~15:30.

- **Kết quả [đo]:** 011_OWN6 = **0,37128**, kém 008_OWN3 (0,37008) 0,0012. Dự đoán 0,3690–0,3698 trượt, và trượt **sai hướng**.
- **Phân tích [tính chính xác]:** MSE tăng 0,00089. Quy tắc 365 ngày làm 992 ô (62 chuỗi) có dự báo khác 0. Kể cả khi doanh số thật của toàn bộ 992 ô đều bằng 0, phần này chỉ làm MSE tăng **tối đa 0,00038**. Vậy ít nhất **0,00051** đến từ phần còn lại: dữ liệu v3 và/hoặc 8 seed. Trong phần đó, chênh lệch tập trung ở SCHOOL AND OFFICE SUPPLIES (25%) và LIQUOR,WINE,BEER (20%). Ở hai nhóm này, v3 dự báo thấp hơn v2.
- **Suy luận [ước đoán]:** có thể một số ngày "cả nước bán 0" mà v3 coi là thiếu dữ liệu thực ra là thật, ví dụ đồ dùng học tập hết mùa, hoặc luật cấm bán rượu Chủ nhật. Điều đó làm lệch dự báo đúng hai nhóm này vào mùa tựu trường. Trên holdout, lợi ích của v3 chỉ là 0,0001–0,0009, nằm trong vùng nhiễu.
- **Quyết định:** quay về **v2** làm nền. Kết quả tốt nhất tự train vẫn là **008_OWN3 = 0,37008**. Chưa sửa pipeline.py.
- **Bài học:** đây là lần thứ ba holdout A/T1 chỉ đúng chiều với những thay đổi lớn (sửa cửa hàng đóng cửa: −0,017), còn với thay đổi nhỏ hơn ~0,002 thì không đáng tin. Hai cửa sổ này cùng rơi vào tháng 7–8/2017, nên không độc lập. Từ nay, thay đổi nào có lợi trên holdout dưới 0,002 thì ghi khoảng dự đoán đủ rộng, **cả hai chiều**.

### 5.28 Đổi mục tiêu: "mọi cách" để lên hạng 1
**Thời điểm:** 24/11, ~16:40.

- **Tình huống:** người dùng quyết định chỉ cần lên hạng 1. Cho phép (1) dò bảng xếp hạng, (2) ghép file công khai. Người dùng tự nộp. Vẫn **không** dùng tài khoản ngoài team.
- **Quan sát [tính chính xác]:**
  - Ghép tối ưu mọi file đã có điểm, kể cả nina2025, cho **0,36883**. Cho phép trọng số âm thì được 0,36876.
  - 6 notebook công khai mới đều là bản sao của nina2025 (khoảng cách 0,006–0,039), gần như không có thông tin mới.
- **Ý tưởng dò:** nộp file = 008 + 0,3 (thang log) cho mọi ô của **một** nhóm hàng. Từ điểm của file này tính được **chính xác** độ lệch trung bình của nhóm hàng đó: `lệch = (ε²·n − N·(s_dò² − s_008²)) / (2·ε·n)`. Sai số do làm tròn 5 chữ số chỉ khoảng 0,0003. Sau đó cộng bù độ lệch vào bất kỳ file nền nào.
- **Kiểm trên holdout [đo]:** giả lập bảng xếp hạng có làm tròn. Điểm dự đoán khớp điểm thật trong 0,0003.
  - A: 0,38549 → 0,38289 (5 lượt dò) → 0,38062 (33 lượt).
  - T1: 0,38383 → 0,38188 (5) → 0,38081 (33).
  - Lần thử đầu dùng bộ giải "trọng số âm" bị suy biến (các file dò phụ thuộc tuyến tính) nên đã bỏ.
- **Ước đoán:** từ nền 0,36883, cần lợi MSE 0,0020. Dò 33 nhóm hàng trên holdout lợi 0,0023–0,0037. **Khả năng vượt hạng 1 sau 20–33 lượt dò: khoảng 50–60%.**
- **Quyết định:** tạo 5 file dò đầu, theo thứ tự nhóm hàng có độ lệch lớn nhất trên holdout. Ghi vào log P01–P05. Điểm sạch 0,37008 được báo cáo riêng.
- **Lưu ý cho báo cáo:** điểm sau khi dò dùng thông tin từ đáp án qua bảng xếp hạng. Không vi phạm luật Kaggle, nhưng không phản ánh năng lực dự báo.

### 5.29 Kết quả 5 lượt dò đầu
**Thời điểm:** 24/11, ~17:30.

- **Đo [tính chính xác từ điểm LB]:** độ lệch trung bình (thật − 008) theo nhóm hàng:
  - HOME AND KITCHEN I **+0,181**: dự báo thấp hẳn. Riêng nhóm này lợi 0,00099 MSE.
  - HOME APPLIANCES −0,079, CLEANING −0,057, LADIESWEAR +0,028, SCHOOL +0,017.
- **Kết quả:** 012 + bù 5 nhóm → **0,36749** (tính chính xác; cắt giá trị âm về 0 chỉ có thể làm tốt hơn). File `013_LBW_probe5.csv`. Còn cách 0,36611 khoảng 0,0010 MSE.

### 5.30 Tiếp dục
**Thời điểm:** 24/11, ~18:00.

- **Đo:** 013_LBW_probe5 = **0,36742** (tính trước ≤ 0,36749, trúng; cắt giá trị âm về 0 làm tốt thêm 0,00007). Dò P06–P09: 0,37512 / 0,36970 / 0,37380 / 0,37405.
- **Quyết định:** Tiếp tục dò tiếp cho team để team đạt được điểm tốt nhất.

### 5.31 Tiếp tục sau khi làm rõ tài khoản; ghép và bù cùng lúc
**Thời điểm:** 24/11, ~18:30.

- **Đo:** dò được thêm MAGAZINES **+0,166** (dự báo thấp), GROCERY II −0,057, LAWN AND GARDEN −0,013, HOME CARE −0,002.
- **Cải tiến:** thay vì ghép trước rồi mới bù, chọn trọng số ghép **cùng lúc** với phần bù theo nhóm hàng. Hàm mục tiêu vẫn tính chính xác (`src/joint_fit.py`).
  - 012 + bù 9 nhóm: 0,36657.
  - Ghép và bù cùng lúc: **0,36635**. File `014_joint_probe9.csv`.
- **Còn thiếu:** 0,00018 MSE để vượt 0,36611. Trên holdout, các lượt dò 11–15 lợi 0,0002–0,0005, nên đủ với khả năng khoảng 60–75% [ước đoán]. Đã tạo probe_10 → probe_14.

### 5.32 Dùng P10–P14: tạo 015, vượt hạng 1 trên giấy
**Thời điểm:** 24/11, ~20:00.

- **Tình huống:** 014_joint_probe9 = 0,36631 (hạng 3). Hạng 1 vẫn là amoogle 0,36611 (kiểm lại lúc 20:00).
- **Đo [tính chính xác từ điểm LB]:** độ lệch trung bình (thật − 008) của 5 nhóm mới:
  - **BEAUTY −0,113**: dự báo cao hẳn. Riêng nhóm này lợi 0,00039 MSE, lớn thứ ba sau HOME AND KITCHEN I và MAGAZINES.
  - HOME AND KITCHEN II −0,071 (lợi 0,00015), AUTOMOTIVE −0,014, DAIRY −0,013, DELI −0,001 (gần 0).
- **Quyết định:** ghép và bù cùng lúc với cả 14 nhóm → **015_joint_probe14.csv**, **PRED ≤ 0,36558 [tính chính xác]**. Vượt hạng 1 khoảng 0,0005, lớn hơn nhiều sai số làm tròn (~0,00001). Trọng số: 0,924 × 014 + 0,034 M1sel + 0,027 M7g + 0,015 S2a. Đã kiểm file: 28.512 dòng, không NaN, không âm.
- **Bài học:** thứ tự dò lấy từ holdout chỉ đúng một phần. BEAUTY đứng thứ 13 trong hàng đợi nhưng là nhóm có lợi lớn thứ 3 trên LB.
- **Bước tiếp, để giữ khoảng cách nếu amoogle cải thiện** [đo trên holdout, `experiments/probe_next.py`]: sau khi đã bù 14 nhóm hàng,
  - dò thêm 19 nhóm hàng còn lại chỉ lợi 0,0002–0,0004 MSE;
  - dò **16 ngày** lợi 0,0008–0,0013 MSE, tức gấp khoảng 4 lần.
  Nhóm theo ngày chồng lên nhóm hàng, nên viết lại phép ghép thành bình phương tối thiểu trên các nhóm chồng nhau (`src/probe_groups.py`). Khi chỉ có nhóm hàng, kết quả khớp đúng 0,36558. Đã tạo P15–P19 (5 ngày); mỗi file dò trung tính sẽ ra khoảng 0,3775.
- **Dự đoán ghi trước [ước đoán]:** 5 ngày đầu lợi khoảng 0,0002–0,0004 MSE, tức file 016 khoảng 0,3651–0,3654.

### 5.33 Notebook công khai mới dùng mạng nơ-ron: đo điểm để trộn
**Thời điểm:** 01/12, ~23:55.

- **Tình huống:** người dùng hỏi có notebook mới mạnh không. `rouaanaim/store-sales-neural-demand-forecasts` (chạy 01/12) đứng **đầu** danh sách notebook xếp theo điểm, trên cả xiewenwei29 và nina2025. API không trả điểm.
- **Quan sát [đo]:** toàn bộ dự báo từ mạng PyTorch (TCN, hurdle, mạng xác suất cửa hàng mở cửa, graph theo nhóm hàng; trộn theo trọng số cố định từng nhóm hàng). Khoảng cách RMS log1p: 0,0792 tới 008_OWN3; 0,0862 tới M1sel; 0,0879 tới 014; 0,0892 tới 015; 0,127 tới các file nina2025. Đây là file **khác xa nhất** mọi thứ đang có (các mô hình cây của mình cách nhau ~0,03).
- **Suy luận [tính chính xác theo công thức 3.1, với điểm R giả định]:** trộn với 014 (0,36631, d = 0,0879):
  - R = 0,370 → w = 0,32, trộn **0,36520** (vượt hạng 1 0,36611);
  - R = 0,372 → 0,36576; R = 0,374 → 0,36613;
  - R ≥ 0,3767 → không lợi (w = 0).
  Ngưỡng hoà vốn ≈ 0,3767. Không đoán được R từ khoảng cách (cận dưới quá lỏng), nên phải nộp nguyên file một lần để đo.
- **Quyết định:** chuẩn bị `submissions/P20_pub_rouaanaim_neural.csv` (bản gốc, đã kiểm 28.512 dòng, không NaN, không âm). Người dùng tự nộp. Có điểm thì đưa vào bài toán trộn cùng 014/015 (công thức 3.4).
- **Dự đoán ghi trước [ước đoán]:** < 0,3795 (vì xếp trên mọi notebook công khai).
- **Kết quả:** P20 = **0,36999** [LB]. Dự đoán "< 0,3795" đúng hướng nhưng quá thận trọng. Một mình notebook này đã ngang 008_OWN3 (0,37008), dù khác nó tới d = 0,079.
- **Bài học:** một file công khai mới có điểm tốt **và** khác xa (d lớn) là thứ đáng giá nhất cho phép trộn. Đáng kiểm tra danh sách notebook định kỳ.

### 5.34 Ghép P20 vào phép ghép chung: tạo 016
**Thời điểm:** 02/12, ~00:10.

- **Tình huống:** có điểm P20 = 0,36999. Hạng 1 vẫn là amoogle 0,36611 (theo lần kiểm gần nhất, 24/11).
- **Quan sát [tính chính xác, `src/probe_groups.py fit`]:** phép ghép chung với mọi file đã có điểm + 14 nhóm hàng đã dò cho **PRED ≤ 0,36413**. Trọng số: 0,449 P20 + 0,359 014 + 0,118 009_OWN4 + 0,036 B0 + 0,029 M7 + 0,009 M7g, cộng các độ bù theo nhóm hàng (lớn nhất: HOME AND KITCHEN I +0,114, BEAUTY −0,113, MAGAZINES +0,099). Phần lợi từ độ bù: 0,00130 MSE.
- **Suy luận:** so với 015 (≤ 0,36558) lợi thêm 0,00145. Khớp với tính tay chỉ trộn P20 + 014 (0,36520) cộng phần bù nhóm. P20 nhận trọng số gần một nửa vì vừa tốt ngang các mô hình của mình vừa khác hẳn chúng.
- **Quyết định:** tạo `submissions/016_joint_neural.csv` (kiểm: 28.512 dòng, không NaN, không âm; d = 0,040 tới 014, 0,033 tới 015, 0,065 tới P20). Người dùng tự nộp. 016 thay 015 làm ứng viên chính; không cần nộp 015.
- **Dự đoán ghi trước [tính chính xác, sai số làm tròn ~0,00001]:** **≤ 0,36413**, tức vượt hạng 1 (0,36611) khoảng 0,002.
- **Cập nhật 02/12 [đo LB]:** hạng 1 đã xuống **amoogle 0,36294** (nộp 01/12 14:42), hạng 2 0,36363. 016 (≤ 0,36413) sẽ đứng **hạng 3**, chưa vượt. Cần thêm ~0,00086 MSE. Hướng còn lại: dò theo ngày P15–P19 (holdout ước lợi 0,0008–0,0013 MSE cho đủ 16 ngày) — giáp ranh.
- **Kết quả:** 016 = **0,36410** [LB], trúng dự đoán ≤ 0,36413 (cắt giá trị âm về 0 làm tốt thêm 0,00003). **Hạng 3** trên LB (sau amoogle 0,36294 và 0,36363). Công thức ghép chung tiếp tục khớp.
- **Bài học:** thêm một file tốt và khác xa (P20) lợi gần gấp đôi 14 lượt dò cộng lại (0,0022 so với 015). Tìm nguồn dự báo khác biệt hiệu quả hơn dò thêm.


---

## 6. Theo dõi độ chính xác của dự đoán

| Bài | Loại dự đoán | Dự đoán | Thực tế | Kết quả |
|---|---|---|---|---|
| B0 | tính chính xác | 0,37930 | 0,37930 | ✓ |
| B1 | tính chính xác | 0,37447 | 0,37447 | ✓ |
| M1b | ước đoán | 0,400 ± 0,006 | 0,41423 | ✗ (lỗi dữ liệu, mục 5.6) |
| M1v2 | ước đoán | 0,378–0,390 | 0,37254 | ✗ (tốt hơn dự đoán) |
| M7 | ước đoán | 0,375–0,395 | 0,37653 | ✓ |
| M7g | ước đoán | 0,372–0,380 | 0,37344 | ✓ |
| M1sel | ước đoán | 0,3718–0,3727 | 0,37184 | ✓ |
| 009_OWN4 (hỗn hợp, thành phần chưa đo) | ước đoán | 0,3696–0,3701 | 0,37015 | ✗ (sát mép, lệch 0,00005) |
| 008_OWN3 (hỗn hợp M1sel + M7 + M7g) | tính chính xác | 0,37008 | 0,37008 | ✓ |
| 011_OWN6 (v3 + quy tắc 365 ngày) | ước đoán | 0,3690–0,3698 | 0,37128 | ✗ (sai hướng: kém 008 0,0012) |
| 012_LBW_all (ghép mọi file theo điểm LB) | tính chính xác | 0,36883 | 0,36884 | ✓ (lệch 0,00001 do làm tròn) |
| 013_LBW_probe5 | tính chính xác (cận trên) | ≤ 0,36749 | 0,36742 | ✓ |
| 014_joint_probe9 | tính chính xác (cận trên) | ≤ 0,36635 | 0,36631 | ✓ |
| 015_joint_probe14 | tính chính xác (cận trên) | ≤ 0,36558 | | không nộp (016 thay) |
| P20_pub_rouaanaim_neural | ước đoán | < 0,3795 | 0,36999 | ✓ (quá thận trọng) |
| 016_joint_neural | tính chính xác (cận trên) | ≤ 0,36413 | 0,36410 | ✓ |

- **Công thức: 4/4 lần kiểm trực tiếp đúng** (thêm 012_LBW_all ngày 24/11) (B0, B1, 008_OWN3). Trước 18/11 tôi từng nói "3/3" là đếm nhầm, vì lần đó tôi tưởng là hỗn hợp B2 nhưng thực ra là M1v2. Con số 3/3 hiện tại là đúng.
- **Ước đoán điểm mô hình mới: 3/5.** Hai lần sai đều rơi vào giai đoạn còn lỗi dữ liệu; sau khi sửa, 3/3 lần gần nhất đều trúng.

---

## 7. Sai sót đã mắc và cách xử lý

| Sai sót | Ảnh hưởng | Xử lý |
|---|---|---|
| Nộp M1 trước khi đủ điều kiện kiểm tra | Không lớn, nhưng lệch quy trình | Bổ sung đủ 4 cửa sổ backtest; từ đó luôn kiểm đủ trước khi đề xuất |
| Quên loại cửa hàng 18, 25 khi chấm cửa sổ B | Điểm cửa sổ B sai (0,77) | Viết hàm chấm điểm chung `src/backtest.py` |
| Lệnh `tail` cắt mất kết quả M2 | Mất 4 phút chạy lại | Ghi log ra file thay vì cắt output |
| Ước đoán LB của M1b từ một điểm đối chiếu duy nhất | Đoán sai 0,014 | Từ đó ghi khoảng rộng và nói rõ là ước đoán |
| Đếm nhầm số lần kiểm chứng công thức | Báo "3/3" thay vì "2/2" | Đã sửa ở phần 6 |
| Tính sai ảnh hưởng của quy tắc ép 0 trong PLAN ("tối đa 0,0005") | Bỏ qua ~0,007 lợi ích suốt một tuần | Đo lại trên holdout (mục 5.25) |

---

## 8. Trạng thái hiện tại và bước tiếp theo

**Kết quả chốt (18/11):**

| Loại | Bài | Điểm |
|---|---|---|
| **Một mô hình** | M1sel (LightGBM dự báo trực tiếp, đã sửa dữ liệu) | **0,37184** [đo] |
| **Trộn 3 mô hình tự train** | 008_OWN3 (M1sel + M7 + M7g, trọng số chọn bằng holdout) | **0,37008** [đo] |
| Pipeline cuối (8 seed) | 010_OWN5 | 0,3699–0,3701 [ước đoán] |
| Hạng 1 (18/11) | | 0,36856 |

- **Không vượt được hạng 1.** Khoảng cách cuối cùng ~0,0014.
- Đi từ mô hình đầu tiên 0,38956 xuống 0,37008: cải thiện **0,0195**. Phần lớn đến từ một bản sửa dữ liệu (mục 5.6) và việc trộn các mô hình khác cấu trúc (mục 5.8–5.9).
- Toàn bộ quá trình tái lập được bằng một lệnh: `.venv/Scripts/python src/pipeline.py`.

**Nếu làm tiếp, hai hướng còn để ngỏ:**
1. Dự báo phân tầng: tổng doanh số cửa hàng × tỉ trọng nhóm hàng.
2. Mạng nơ-ron trên chuỗi thời gian.

Cả hai đều có cấu trúc khác hẳn các mô hình hiện tại, là điều kiện cần để trộn có lợi (mục 3.1).

---

## Phụ lục: khung cho mục nhật ký mới

```markdown
### 5.X <Tên quyết định>
**Thời điểm:** <ngày giờ>

- **Tình huống:** <đang ở đâu, vấn đề gì>
- **Quan sát [đo]:** <số liệu>
- **Suy luận:** <vì sao nghĩ vậy, các phương án đã cân nhắc>
- **Quyết định:** <chọn gì, ai quyết>
- **Dự đoán ghi trước:** <số, nhãn [ước đoán]/[tính chính xác]>
- **Kết quả:** <số đo được>
- **Bài học:** <điều rút ra>
```

