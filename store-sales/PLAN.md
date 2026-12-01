# Store Sales – Time Series Forecasting: kế hoạch thực thi để vượt top 1

Cập nhật 2026-11-16. Phiên này chỉ khảo sát và đo đạc; chưa train mô hình nào và chưa nộp bài nào.
Mục tiêu: điểm leaderboard (RMSLE) **< 0.36902**.

Quy ước độ tin cậy trong tài liệu này:
- **[đo]** = mình tự tính trên dữ liệu/ file ở máy này (script trong `experiments/`).
- **[nguồn]** = người khác công bố, mình chưa kiểm chứng.
- **[giả định]** = chưa có số đo, phải kiểm tra ở phiên thực thi.

---

## Cập nhật 2026-11-17 (phiên thực thi)

**Mục tiêu làm rõ: vượt top 1 chỉ bằng mô hình tự xây.** Không trộn file dự báo công khai (nina2025…). Được dùng ý tưởng công khai (sửa khuyến mãi 16/08, kiến trúc notebook).

Kết quả đã đo (log: `logs/submissions.csv`):
| Bài | Loại | LB |
|---|---|---|
| B0, S2, S2a, S2b, B1 | file công khai + sửa ngày 16 | 0.37930 / 0.37511 / 0.37564 / 0.37827 / 0.37447 |
| M1 (cũ) | tự xây | 0.38956 |
| M1b (cũ) | tự xây | 0.41423 |
| **M1v2** | tự xây, sửa ngày cửa hàng đóng cửa = NaN | **0.37254** |
| Hỗn hợp tự xây tốt nhất | 0.95 M1v2 + 0.05 M1b | 0.37243 (tính) |

Bài học: (1) công thức 3.1 khớp LB 3/3 lần; (2) ước đoán LB từ holdout sai 2/2 lần — holdout không thấy lỗi cửa hàng 18/25 đóng cửa 2016 lọt vào đặc trưng năm trước; (3) sửa ngày 16 có lợi cho SCHOOL + 7 nhóm, có hại cho 25 nhóm còn lại.

Ưu tiên mới: M7 kiểu Darts tự viết (đệ quy, theo nhóm hàng) > M6 CatBoost > M1v2 sửa ngày 16 chọn lọc > M4 / M_school / M5. Mục 5.8 ("không xây lại họ Darts") hết hiệu lực.

## 0. Tóm tắt cho phiên thực thi

1. Bạn (người dùng) phải bấm **Join Competition** trên trang cuộc thi trước; MCP báo tài khoản chưa có team nên chưa nộp được.
2. Điểm LB là hàm bậc hai chính xác của các bài đã nộp (mục 3). Mỗi bài nộp là một phép đo; trọng số trộn tối ưu tính được ngay tại máy, không cần dò.
3. Hai bài nộp đầu tiên không cần train gì: trộn 2 file công khai (dự đoán LB 0.37930), rồi bản sửa đột biến khuyến mãi ngày 16/08.
4. Sau đó xây 4–6 mô hình khác họ với các file công khai, nộp từng cái, trộn bằng công thức.
5. Điều kiện toán học để xuống dưới 0.36902: cần một ứng viên cỡ 0.378 nằm cách hỗn hợp hiện tại ≥ 0.18 (RMS trong log1p), hoặc ba họ mô hình khác nhau (bảng ở mục 3.3).

---

## 1. Việc phải làm trước khi nộp bài

| Việc | Ai | Trạng thái |
|---|---|---|
| Bấm Join Competition / chấp nhận luật tại trang cuộc thi | Người dùng | **Chưa** – MCP trả `You do not have a Team in this Competition` [đo] |
| venv `store-sales/.venv` | Đã xong | pandas 3.1.1, numpy 2.5.5, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, scikit-learn 1.9.1 [đo] |
| Dữ liệu `data/raw/` | Đã xong | 7 file CSV |
| File công khai có điểm đã biết `data/public_subs/` | Đã xong | xem mục 2.6 |
| Kiểm tra lệnh nộp bài | Phiên sau | `kaggle competitions submit -c store-sales-time-series-forecasting -f <file> -m "<mô tả>"`; chưa xác minh |

Lưu ý pandas 3.x: `DatetimeIndex.dayofweek` đã bị đánh dấu deprecated, dùng `day_of_week`.

---

## 2. Sự thật đã xác minh

### 2.1 Cuộc thi
- 54 cửa hàng × 33 nhóm hàng = **1.782 chuỗi**; train 2013-01-01 → 2017-08-15 (1.684 ngày, thiếu 4 ngày 25/12); test 2017-08-16 → 2017-08-31 (16 ngày, **28.512 dòng**) [đo].
- Metric RMSLE = RMSE trên `log1p(sales)`.
- LB chấm toàn bộ test, không có private split [nguồn: FAQ]. 5 lượt nộp/ngày. Bài nộp hết hạn sau khoảng 2 tháng.
- Ngày cắt 2017-08-15 là **thứ Ba**; ngày test đầu 16/08 là thứ Tư; 31/08 là thứ Năm và là ngày lương.

### 2.2 Leaderboard ngày 2026-11-16 [đo qua MCP]
| Hạng | Điểm | Ghi chú |
|---|---|---|
| 1 | 0.36902 | StudyExchange, nộp 04/11 |
| 2 | 0.36937 | nộp 16/11 |
| 3 | 0.36960 | nộp 16/11 |
| 5 | 0.37020 | |
| 10 | 0.37195 | |
| 13 | 0.37281 | Volodymyr Borysenko, tác giả notebook về đột biến khuyến mãi 16/08 |
| 20 | 0.37699 | |
| 38 | 0.37947 | ngang notebook h-blend công khai |
| 100 | 0.38864 | |

Hạng 2 và 3 vừa nộp hôm nay, nên mốc 0.36902 có thể bị hạ.

### 2.3 Đột biến khuyến mãi ngày 16/08 (đòn bẩy lớn nhất đã biết)
- Tổng số mặt hàng khuyến mãi 16/08: **30.539**, so với 16.524 (02/08), 16.117 (09/08), 16.500 (23/08). Tỷ lệ **1,86×** so với các thứ Tư lân cận [đo].
- Số chuỗi có khuyến mãi 16/08 vượt mức cao nhất 56 ngày trước đó: **439**; với 23/08 chỉ 49 [đo].
- Tỷ lệ 16/08 so với 23/08 theo nhóm: LAWN AND GARDEN 5,17×; SCHOOL AND OFFICE SUPPLIES 4,68×; LINGERIE 4,64×; HOME AND KITCHEN II 4,57×; HOME AND KITCHEN I 4,27×; LIQUOR,WINE,BEER 2,80×; DELI 2,34×; PRODUCE 2,19× [đo].
- Ngày 30/08 cũng cao: 21.491 (1,30× thứ Tư thường) [đo].
- File công khai 0.37984 dự báo ngày 16/08 cao hơn ngày 23/08 trung bình **+0,106** log; riêng SCHOOL AND OFFICE SUPPLIES **+0,878**, LINGERIE +0,419, HOME AND KITCHEN II +0,308, BEAUTY +0,288 [đo].
- Ví dụ: cửa hàng 36 (Libertad), đồ dùng học tập: file công khai dự báo 32,1 đơn vị ngày 16/08, trong khi thực tế 01–15/08 trung bình 0,9 [đo].
- Bình phương chênh lệch giữa dự báo ngày 16 và ngày 23 của file 0.37984: 0,0800 trên các dòng ngày 16, tức **0,0050 MSE trên toàn bộ test** [đo]. Đây là biên độ tối đa mà việc sửa ngày 16 có thể thay đổi MSE (hiện tại MSE = 0,37984² = 0,14428).
- Volodymyr Borysenko (hạng 13) báo: thay khuyến mãi 16/08 bằng giá trị 23/08 đưa LightGBM của họ từ khoảng 0,400 xuống 0,378; dùng 09/08 làm nguồn cho kết quả gần như nhau [nguồn].
- Marvin O báo pipeline direct LightGBM đạt 0,383 trên holdout nhưng 0,41968 trên LB khi không sửa [nguồn]. Hai nguồn độc lập cùng chỉ vào một nguyên nhân.

### 2.4 Chuỗi không bán (luật zero) [đo]
| Không bán trong N ngày cuối | Số chuỗi |
|---|---|
| 14 | 144 |
| 21 | 127 |
| 56 | 96 |
| 365 | 65 |
| toàn bộ lịch sử | 53 |

- Các file công khai đều ép 0 đúng **127 chuỗi** (2.032 dòng = 127 × 16), tức luật 21 ngày.
- 62 chuỗi "zero-21 nhưng không zero-365": BOOKS 21, BABY CARE 17, HOME APPLIANCES 12, SCHOOL AND OFFICE SUPPLIES 11, LADIESWEAR 1.
- Kiểm lại trên 6 ngày cắt quá khứ: 4–8% chuỗi zero-21 bán trở lại trong 16 ngày. Chi phí ép 0 thường nhỏ (MSE 0,003–0,015 trên các chuỗi đó), trừ 2 cửa sổ: sau 2017-03-20 (0,296) và sau 2017-07-30 (0,115). Luật 365 ngày có chi phí bằng 0 ở 5/6 cửa sổ.
- Kết luận: luật zero ảnh hưởng tối đa cỡ 0,0005 MSE; ưu tiên thấp, trừ 11 chuỗi đồ dùng học tập.

### 2.5 Sai số nằm ở đâu [đo, baseline trung bình cùng thứ trên holdout 31/07–15/08/2017, RMSLE 0,5286]
- SCHOOL AND OFFICE SUPPLIES chiếm **39,9%** tổng sai số bình phương (RMSLE riêng 1,918).
- Tiếp theo: LINGERIE 5,3%; GROCERY II 4,1%; BEAUTY 3,6%; CELEBRATION 3,5%; AUTOMOTIVE, MAGAZINES, HARDWARE mỗi nhóm 3,3%.
- Các nhóm doanh số lớn (PRODUCE, DAIRY, BREAD/BAKERY, GROCERY I) mỗi nhóm ≤ 0,5%.
- Theo mức doanh số (trung bình log1p 28 ngày cuối): mức 2–4 chiếm 37,7% sai số, mức 4–6 chiếm 24,3%, mức 1–2 chiếm 18,8%, mức 0–1 chiếm 15,2%, mức ≥ 6 chỉ 4,0%.
- Đồ dùng học tập 2017: 01–15/08 bán 2.320–5.415 đơn vị/ngày, cùng kỳ 2016 chỉ 75–551. Tập trung ở cửa hàng 44–50 (Quito, Ambato), 9, 20, 18. Năm 2016 các cửa hàng này tăng dần trong 16–31/08 (395 → 1.198).
- File 0.37984 dự báo các cửa hàng lớn giảm so với 09–15/08: cửa hàng 45 dự báo 303/ngày so với thực tế 519; cửa hàng 44: 300 so với 377; cửa hàng 49: 170 so với 234.

### 2.6 Ngày lễ trong cửa sổ test [đo]
- Chỉ có **2017-08-24, Fundación de Ambato** (địa phương): cửa hàng 23 và 50. Năm 2016 cùng ngày cũng có.
- Ngay trước cửa sổ: 11/08 nghỉ bù quốc gia, 15/08 Fundación de Riobamba (cửa hàng 14).

### 2.7 File công khai có điểm đã biết [đo khoảng cách, nguồn điểm: tên file do nina2025 đặt]
Thư mục `data/public_subs/nina2025_anchors/`. Khoảng cách RMS trong log1p:

| | 0.37982 | 0.37984 | 0.38006 | 0.38040 |
|---|---|---|---|---|
| 0.37982 | 0 | 0,0045 | 0,0125 | 0,0489 |
| 0.37984 | | 0 | 0,0117 | 0,0486 |
| 0.38006 | | | 0 | 0,0484 |

- Ba file đầu gần như một mô hình (Darts LightGBM theo nhóm hàng). Chỉ 0.38040 khác đáng kể.
- `data/public_subs/xiewenwei29/submission` (LightGBM + XGBoost kiểu Darts): cách các file trên 0,026; điểm LB chưa biết.
- `data/public_subs/nina2025_hblend/submission.csv`: cách 0,016; điểm chưa biết.

---

## 3. Công cụ chính: công thức điểm của hỗn hợp

### 3.1 Công thức
Gọi `p_i` là vector `log1p` dự báo của bài nộp i, `s_i` là điểm LB của nó, `D_ij` là khoảng cách RMS giữa `p_i` và `p_j`. Với mọi bộ trọng số có tổng bằng 1:

```
MSE(Σ w_i p_i) = Σ w_i s_i²  −  ½ Σ_i Σ_j w_i w_j D_ij²
điểm LB = sqrt(MSE)
```

Đây là đẳng thức đại số, không phải xấp xỉ. `D_ij` tính tại máy. Sai số duy nhất đến từ việc LB làm tròn 5 chữ số (khoảng ±4e-6 trên MSE mỗi thành phần).

Trường hợp 2 thành phần (A = s_a², M = s_m², d = khoảng cách):
```
t* = (A − M + d²) / (2 d²)        (kẹp vào [0, 1])
MSE(t*) = A − (A − M + d²)² / (4 d²)
```

### 3.2 Kiểm tra sơ bộ [đo]
- Trộn đều 3 file (0.37982, 0.38006, 0.38040) trong log: công thức cho **0,37938**. nina2025 báo 0,37946 cho bản trộn 3 file của họ (họ trộn trong không gian gốc và có hiệu chỉnh theo thứ hạng, nên không trùng hoàn toàn).
- Hỗn hợp tốt nhất của 4 file: **0,6 × [0.37982] + 0,4 × [0.38040] → 0,37930**.
- Bài nộp đầu tiên dùng để xác nhận công thức và điểm của các file: nếu LB lệch khỏi 0,37930 quá 0,00003 thì phải nộp riêng từng file để đo lại.

### 3.3 Cần gì để xuống dưới 0.36902 [đo, tính từ công thức]
Điểm của hỗn hợp tối ưu giữa hỗn hợp công khai (0,37930) và một ứng viên có điểm LB `m`, cách nó `d`:

| m \ d | 0,05 | 0,08 | 0,10 | 0,12 | 0,15 | 0,18 | 0,20 |
|---|---|---|---|---|---|---|---|
| 0,376 | 0,3760 | 0,3752 | 0,3741 | 0,3727 | 0,3700 | **0,3667** | **0,3641** |
| 0,378 | 0,3777 | 0,3765 | 0,3753 | 0,3738 | 0,3711 | **0,3678** | **0,3652** |
| 0,380 | 0,3788 | 0,3775 | 0,3763 | 0,3749 | 0,3722 | **0,3688** | **0,3662** |
| 0,383 | 0,3793 | 0,3786 | 0,3776 | 0,3762 | 0,3736 | 0,3703 | **0,3677** |
| 0,386 | 0,3793 | 0,3792 | 0,3785 | 0,3773 | 0,3749 | 0,3717 | 0,3691 |
| 0,390 | 0,3793 | 0,3793 | 0,3792 | 0,3784 | 0,3763 | 0,3733 | 0,3709 |

Đọc bảng: một mô hình 0,380 cách 0,18 (tương quan sai số khoảng 0,89 với hỗn hợp công khai) là đủ. Mô hình giống các file công khai (d < 0,08) gần như vô dụng dù điểm tốt. Vì vậy tiêu chí chọn mô hình là **khác biệt**, không chỉ điểm đơn lẻ.

### 3.4 Quy trình mỗi lần có ứng viên mới
1. Tính `d` giữa ứng viên và hỗn hợp tốt nhất hiện tại. Nếu `d < 0,06` thì không nộp (lợi tối đa d²/4 = 0,0009 MSE).
2. Nộp ứng viên, ghi điểm vào `logs/submissions.csv`.
3. Giải bài toán bậc hai: tối thiểu hoá công thức 3.1 với `w ≥ 0`, `Σw = 1` trên mọi bài đã có điểm (`scipy.optimize.minimize`, SLSQP).
4. Chỉ nộp hỗn hợp tối ưu khi điểm dự đoán tốt hơn điểm tốt nhất hiện có ≥ 0,0002.

### 3.5 Giới hạn tự đặt về việc dùng LB
- **Làm:** chọn trọng số giữa các dự báo thật của mô hình, toàn cục hoặc theo tối đa 6 nhóm thô (nhóm hàng, khối ngày). Trộn theo nhóm cần thêm 1 bài nộp "lai" cho mỗi nhóm: bài lai chỉ khác ở nhóm đó, hiệu điểm cho biết chính xác chênh lệch sai số của hai mô hình trên nhóm.
- **Không làm:** cộng/trừ hằng số để dò sai lệch của test, hay dò giá trị thật của từng chuỗi. Đó là khớp đáp án chứ không phải dự báo, và luật yêu cầu tôn trọng tinh thần cuộc thi.

---

## 4. Hàng đợi bài nộp

Nộp theo thứ tự; mỗi dòng là một lượt. Mọi phép trộn đều trong không gian log1p rồi `expm1`, cắt dưới tại 0.

### Đợt 1 – không cần train (làm ngay khi đã Join)
| # | Bài nộp | Định nghĩa chính xác | Kỳ vọng | Quyết định sau khi có điểm |
|---|---|---|---|---|
| S1 | `B0` | 0,6 × `0.37982.csv` + 0,4 × `0.38040.csv` | 0,37930 ± 0,00003 | Lệch hơn → nộp riêng `0.37982.csv` và `0.38040.csv` để đo lại, sửa bảng điểm |
| S2 | `B0_d16` | `B0`, riêng các dòng ngày 2017-08-16 thay bằng giá trị của chính `B0` cho cùng (cửa hàng, nhóm hàng) ngày 2017-08-23 | Chưa biết; tốt nhất khoảng 0,373 | Tính `t*` theo 3.1 với `d` giữa B0 và B0_d16. `t* ≥ 1` → dùng B0_d16 làm nền. `0 < t* < 1` → nền mới `B1` = điểm tối ưu trên đoạn thẳng. `t* ≤ 0` → giả thuyết sai với họ Darts, giữ B0 |

Nếu S2 cải thiện ≥ 0,001, làm thêm 2 bài lai để tách theo nhóm:
| # | Bài nộp | Định nghĩa |
|---|---|---|
| S2a | `B0` + sửa ngày 16 chỉ cho SCHOOL AND OFFICE SUPPLIES | 54 dòng thay đổi |
| S2b | `B0` + sửa ngày 16 chỉ cho 7 nhóm có tỷ lệ khuyến mãi ≥ 2,3×: LAWN AND GARDEN, LINGERIE, HOME AND KITCHEN I, HOME AND KITCHEN II, LIQUOR,WINE,BEER, DELI, BEAUTY | |

Phần còn lại (25 nhóm) suy ra bằng phép trừ từ S2. Mỗi nhóm lấy `t*` riêng.

### Đợt 2 – mô hình tự xây (mục 5)
| # | Bài nộp | Điều kiện nộp |
|---|---|---|
| S3 | `M1` direct LightGBM, khuyến mãi 16/08 đã sửa | holdout A ≤ 0,390 và `d` tới nền ≥ 0,06 |
| S4 | `M2` ridge theo nhóm hàng, khuyến mãi 16/08 đã sửa | holdout A ≤ 0,425 và `d` ≥ 0,10 |
| S5 | Hỗn hợp tối ưu theo 3.4 | điểm dự đoán tốt hơn ≥ 0,0002 |
| S6 | `M1b` lag-16 LightGBM | `d` tới hỗn hợp ≥ 0,06 |
| S7 | `M4` LightGBM riêng từng nhóm hàng | như trên |
| S8 | `M5` LightGBM chỉ dùng 2017, ba hàm mất mát | như trên |
| S9 | `M6` CatBoost trên đặc trưng của M1 | như trên |
| S10 | Hỗn hợp tối ưu | như S5 |

### Đợt 3 – tinh chỉnh theo nhóm (chỉ khi đã ≤ 0,372)
| # | Bài lai | Mục đích |
|---|---|---|
| S11 | Hỗn hợp, riêng SCHOOL AND OFFICE SUPPLIES lấy từ `M_school` (mục 5.7) | nhóm chiếm sai số lớn nhất |
| S12 | Hỗn hợp, riêng 62 chuỗi zero-21-không-zero-365 lấy dự báo của M1 thay vì 0 | đo luật zero (992 dòng) |
| S13 | Hỗn hợp với trọng số riêng cho khối ngày 17–23 và 24–31 | sai số tăng theo horizon |
| S14 | Hỗn hợp, ngày 30/08 dùng khuyến mãi đã kẹp về mức 23/08 | đột biến thứ hai (1,30×) |

### Mốc và điều kiện dừng
| Mốc | LB | Dự kiến đạt sau |
|---|---|---|
| M1 | ≤ 0,3793 | S1 |
| M2 | ≤ 0,3760 | S2 nếu giả thuyết ngày 16 đúng, hoặc S5 |
| M3 | ≤ 0,3720 | S10 |
| M4 | < 0,36902 | Đợt 3 |

Dừng khi vượt top 1 với biên ≥ 0,0005, hoặc khi 8 ứng viên liên tiếp mỗi cái cải thiện hỗn hợp < 0,0001. Nộp lại bài tốt nhất mỗi 50 ngày.

---

## 5. Đặc tả mô hình

Chung cho mọi mô hình:
- Ma trận `Y` kích thước 1.782 × 1.704 (2013-01-01 → 2017-08-31), giá trị `log1p(sales)`; đặt NaN cho 25/12 và 01/01.
- Ma trận khuyến mãi `P` cùng kích thước, gồm cả test.
- **Bản sửa khuyến mãi (`P16fix`)**: `P[:, 2017-08-16] := P[:, 2017-08-23]`. Biến thể để so: `P16min` = min(giá trị 16/08, giá trị lớn nhất 56 ngày cuối của chuỗi).
- Ngày lễ phân giải theo cửa hàng: bỏ dòng `transferred=True`; National áp cho mọi cửa hàng, Regional theo `state`, Local theo `city`; 7 cờ: hol_nat, hol_reg, hol_loc, bridge, additional, workday, event.
- Giá dầu: forward-fill rồi back-fill.
- Bỏ khỏi train mọi dòng có ngày cắt hoặc ngày đích trong 2016-04-16 → 2016-05-31 (động đất), và các chuỗi chưa từng bán tính đến ngày cắt.
- Hậu xử lý: cắt dưới 0; ép 0 cho chuỗi không bán 21 ngày cuối (127 chuỗi) để nhất quán với file công khai; luật này sẽ được đo ở S12.

### 5.1 M1 – direct multi-horizon LightGBM (toàn cục)
Dựa trên pipeline công khai của marvinoka4 (`store-sales-direct-multi-horizon-lightgbm`), bổ sung `P16fix`.
- Mỗi dòng train = (chuỗi, ngày cắt c, horizon h = 1..16). Ngày cắt lùi từng **7 ngày** từ ngày cắt dự báo, bắt đầu từ **2015-01-01** (khoảng 136 ngày cắt, khoảng 3,7 triệu dòng).
- Đặc trưng theo chuỗi tại c: giá trị cuối; trung bình 3/7/14/28/56/112 ngày; độ lệch chuẩn 7/28/112; `mean_7 − mean_28`; `mean_28 − mean_112`; số ngày bằng 0 trong 14/56 ngày; số ngày từ lần bán cuối (kẹp 400); tuổi chuỗi (kẹp 2000); tổng khuyến mãi 14/56 ngày; tổng khuyến mãi 16 ngày tới; trung bình 28 ngày cùng kỳ năm trước (c − 364); biến động 16 ngày cùng kỳ năm trước; chênh mức so với năm trước; trung bình `mean_14` theo cửa hàng và theo nhóm hàng; xu hướng trung bình theo cửa hàng.
- Đặc trưng theo ngày đích t = c + h: h; trung bình cùng thứ 4/12/52 tuần và chênh so với `mean_28` / `mean_112`; giá trị t − 364; trung bình 7 ngày quanh t − 364; thứ, ngày trong tháng, tháng, ngày trong năm; ngày lương (15 hoặc cuối tháng); sau ngày lương (1 hoặc 16); khuyến mãi tại t, t−1, t+1; `log1p(promo_t) − log1p(promo_sum_56/56)`; 7 cờ ngày lễ + `hol_any` tại t−1, t+1; giá dầu tại t; thay đổi giá dầu 28 ngày.
- Biến phân loại: store_nbr, family, city, state, type, cluster.
- LightGBM: `objective=regression`, `learning_rate=0.05`, `num_leaves=255`, `min_data_in_leaf=100`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`, `lambda_l2=1.0`, `max_bin=255`, **800 vòng**, trung bình **3 seed** (0, 1, 2).
- Số tham chiếu [nguồn]: holdout A 0,3838; holdout B 0,3864; LB của bản không sửa khuyến mãi 0,41968 (đã trộn 20% lag-16).

### 5.2 M1b – lag-16 LightGBM
- Mỗi ngày đích dùng đặc trưng tại ngày cắt đúng 16 ngày trước; train mọi ngày từ **2016-06-01**; cùng tham số M1, 800 vòng.
- [nguồn] Trộn 0,8 × M1 + 0,2 × M1b: holdout A 0,3829; B 0,3809.

### 5.3 M2 – ridge theo nhóm hàng (33 mô hình)
- Dữ liệu: **224 ngày** cuối, gộp 54 cửa hàng của một nhóm hàng.
- Biến: mức riêng từng cửa hàng (phạt 1e-6); thứ × cửa hàng; 3 cờ lịch (ngày lương; ngày 1 hoặc 16; ngày ≤ 5); 7 cờ ngày lễ; `log1p(promo)` trừ trung bình của chuỗi trong cửa sổ. Không có xu hướng.
- Phạt ridge **alpha = 30** cho mọi biến trừ mức cửa hàng.
- [nguồn] Một mình: holdout A 0,4163; B 0,4059. Trộn 20% vào LightGBM: A 0,3814; B 0,3765; LB cải thiện 0,0096 (0,41968 → 0,41008).

### 5.4 M4 – direct LightGBM riêng từng nhóm hàng (33 mô hình)
- Cùng đặc trưng M1 (bỏ `family`), ngày cắt từ 2015-01-01, bước 7 ngày.
- `num_leaves=31`, `min_data_in_leaf=50`, `learning_rate=0.03`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `lambda_l2=1.0`, **600 vòng**, 3 seed. [giả định: tham số khởi điểm, chỉnh trên holdout A và B]

### 5.5 M5 – LightGBM chỉ dùng 2017, độ trễ ≥ 16
Theo notebook `beraterolelk/rank-100-sota-store-sales-microseasonal-ensemble`.
- Train từ 2017-01-01; bỏ cửa hàng 52 trước 2017-04-20.
- Độ trễ 16–28, 35, 42; trung bình trượt 7/14/28 và độ lệch chuẩn 7 trên chuỗi trễ 16; EMA span 7; tỷ lệ 7/28; trung bình cùng thứ 6 tuần.
- Trọng số mẫu `exp(số ngày / 150)`.
- Ba mô hình: L2 (0,45), Huber (0,35), Fair (0,20); `learning_rate=0.04`, `num_leaves` 64/60/56, `min_child_samples=25`, `feature_fraction=0.75`, tối đa 1.200 vòng, dừng sớm 40.
- Điểm LB chưa được tác giả công bố.

### 5.6 M6 – CatBoost trên đặc trưng M1
- `depth=8`, `learning_rate=0.05`, `iterations=1500`, `l2_leaf_reg=3`, `loss_function=RMSE`, biến phân loại như M1. [giả định]

### 5.7 M_school – riêng SCHOOL AND OFFICE SUPPLIES
- Tách hai nhóm cửa hàng: 10 cửa hàng đang trong mùa (44, 45, 46, 47, 48, 49, 50, 9, 20, 18) và 44 cửa hàng còn lại.
- Nhóm trong mùa: so 3 phương án trên holdout A và trên cửa sổ 2016-08-16 → 08-31: (a) giữ mức trung bình cùng thứ 14 ngày cuối; (b) mức đó nhân với hình dạng 16 ngày kế tiếp của 2016 đã dịch theo đỉnh mùa; (c) dự báo của M1.
- Nhóm còn lại: trung bình cùng thứ 28 ngày, không dùng khuyến mãi.

### 5.8 Không xây lại họ Darts
Bốn file công khai đã đại diện cho họ này. Chỉ xây lại (với `P16fix`) nếu S2 cho thấy sửa ngày 16 có lợi ≥ 0,002, vì khi đó bản train lại sẽ chính xác hơn phép thay thế ngày 23.

---

## 6. Backtest

| Cửa sổ | Ngày cắt | Ngày đánh giá | Ghi chú |
|---|---|---|---|
| A | 2017-07-30 | 07-31 → 08-15 | để so với số công khai |
| B | 2016-08-15 | 2016-08-16 → 08-31 | bỏ cửa hàng 18 và 25 (đóng cửa) |
| T1 | 2017-07-25 | 07-26 → 08-10 | thứ Ba, cùng thứ với ngày cắt thật |
| T2 | 2017-06-27 | 06-28 → 07-13 | thứ Ba |

Số tham chiếu trên A: baseline trung bình cùng thứ 0,5286 [đo]; M1 0,3838 [nguồn]; M1+M1b+M2 0,3814 [nguồn].

Quy tắc:
- Một thay đổi được giữ khi cải thiện trung bình 4 cửa sổ và không làm xấu quá 0,002 ở cửa sổ nào.
- Backtest dùng để loại mô hình hỏng và chọn siêu tham số. Trọng số trộn lấy từ công thức LB (mục 3), không lấy từ backtest.
- Với mỗi ứng viên, báo cáo thêm khoảng cách `d` tới hỗn hợp hiện tại trên test.

---

## 7. Cấu trúc thư mục

```
store-sales/
  PLAN.md
  .venv/
  data/raw/                      7 file gốc
  data/public_subs/              file công khai (không chạy mã từ đây)
  experiments/eda_facts.py       số liệu mục 2
  experiments/eda_facts2.py      số liệu mục 2.3, 2.5, 3.3
  src/panel.py                   Y, P, ngày lễ, dầu, P16fix
  src/features.py                đặc trưng M1
  src/models/{m1,m1b,m2,m4,m5,m6,school}.py
  src/backtest.py                4 cửa sổ
  src/blend.py                   công thức 3.1, QP, bài lai
  preds/<model>/{A,B,T1,T2,test}.parquet
  submissions/NNN_<tên>.csv
  logs/submissions.csv           số thứ tự, file, mô tả, điểm dự đoán, điểm LB, ngày
```

---

## 8. Rủi ro

- **Chưa Join**: không nộp được cho tới khi người dùng chấp nhận luật.
- **Điểm trong tên file công khai sai**: S1 phát hiện ngay.
- **Giả thuyết ngày 16 không đúng với họ Darts**: khi đó nền vẫn là 0,37930 và toàn bộ lợi phải đến từ mô hình tự xây; bảng 3.3 cho biết cần `d ≥ 0,18`.
- **Mô hình tự xây quá giống file công khai** (`d < 0,08`): chuyển ưu tiên sang M2, M5 và M_school là những mô hình khác cấu trúc nhất.
- **Mốc top 1 dịch xuống**: hạng 2 và 3 nộp ngày 16/11.
- **Chưa đo được**: điểm LB của bất kỳ mô hình tự xây nào; mọi số [nguồn] cần tái lập.
