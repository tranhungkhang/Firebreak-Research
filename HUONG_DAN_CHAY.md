# Hướng dẫn tự chạy: kiểm chứng lần đầu M0a, M0b, M1

File cần dùng: `3_chay_nhieu_lan.py` (cùng thư mục với hướng dẫn này).
Mục tiêu: tự chạy mô hình 100 lần, tự đọc bảng và hình, tự viết được đoạn kết quả cho báo cáo 28/11.

---

## 0. Seed là gì, có phải tự tạo không?

**Không cần tự tạo.** Seed chỉ là một con số dùng để khởi động bộ sinh số ngẫu nhiên. Cùng seed thì CA rút ra đúng cùng một dãy số ngẫu nhiên, nên ra đúng cùng một đám cháy. Khác seed thì ra đám cháy hơi khác.

Script tự dùng seed 1, 2, 3, ..., N. Bạn chỉ chọn N bằng `--seeds`. Nhờ vậy:
- Ai chạy lại với cùng seed cũng ra đúng số của bạn (tái lập được, thầy hỏi là trả lời được).
- M0b và M1 dùng chung seed, nên "lần chạy số 7 của M0b" và "lần chạy số 7 của M1" gặp cùng dãy số ngẫu nhiên. So hai mô hình theo từng cặp như vậy công bằng hơn.

Muốn thử bộ seed khác: `--seed-dau 1001` (sẽ dùng 1001 đến 1100).

---

## 1. Chuẩn bị (5 phút)

1. Chép `3_chay_nhieu_lan.py` vào **cùng thư mục với `1_MODULE.py`**.
2. Kiểm tra có đủ 3 file dữ liệu, để cùng thư mục đó hoặc trong thư mục con `research/` (script tự tìm cả hai chỗ):
   - `env_hoang_lien.npz` (môi trường CA, tạo bởi `1_MODULE.py`)
   - `vung_chay_luoi.npz` (vùng cháy thật trên lưới, tạo bởi `1_grid.py`)
   - `thoi_tiet_hoang_lien.csv` (thời tiết theo giờ, tạo bởi `1_weather.py`)
3. Cài thư viện (nếu máy chưa có):
   ```
   pip install numpy pandas scipy matplotlib requests
   ```

---

## 2. Chạy thử 5 seed (khoảng 30 giây)

Mở Terminal / PowerShell tại thư mục đó, gõ:
```
python 3_chay_nhieu_lan.py --seeds 5 --out thu_5_seed
```
(Trên Windows nếu `python` không chạy thì thử `py`.)

**Tự kiểm tra ngay 3 dòng đầu.** Nếu đúng như dưới đây thì dữ liệu đã nạp chuẩn:
```
Ô phát cháy: hàng 247, cột 253; số ô cháy ban đầu: 29
T0 = 2024-02-19 12:53; so thô tại bước 122 (61.0 giờ, T_KET_THUC = 2024-02-22 01:34)
Diện tích cháy thật: ngưỡng 0,10: 2877 ô = 253.5 ha, ngưỡng 0,20: 2310 ô = 203.5 ha, ngưỡng 0,27: 2072 ô = 182.6 ha
```

---

## 3. Chạy thật 100 seed

```
python 3_chay_nhieu_lan.py --seeds 100 --workers 4
```
- `--workers 4`: chạy song song 4 tiến trình. Máy yếu hoặc gặp lỗi thì bỏ tham số này (chạy tuần tự, khoảng 5 đến 10 phút).
- Kết quả nằm trong thư mục `ket_qua_M0_M1/`.

---

## 4. Đọc kết quả

| File | Là gì | Dùng để |
|---|---|---|
| `bang_chinh.csv` | Bảng tóm tắt M0a, M0b, M1 (ngưỡng dNBR 0,20), dạng trung bình ± độ lệch chuẩn | Bảng chính trong báo cáo |
| `hinh_1_ban_do.png` | Bản đồ: vùng cháy thật, M0a, xác suất cháy của M0b và M1 | Hình minh họa hình dạng |
| `hinh_2_dien_tich_theo_thoi_gian.png` | Diện tích cháy theo giờ, so với diện tích thật | Thấy mô hình cháy quá to, và lúc nào đạt diện tích thật |
| `hinh_3_hoi_tu.png` | Trung bình cộng dồn theo số lần chạy | Chứng minh 100 lần là đủ |
| `hinh_4_phan_bo_chi_so.png` | Mỗi chấm là một lần chạy | Thấy độ dao động giữa các seed |
| `chi_so_tung_lan.csv` | Mọi chỉ số của từng lần chạy | Tra cứu, vẽ thêm |
| `tong_hop.csv` | Trung bình, độ lệch chuẩn, khoảng tin cậy 95% của mọi chỉ số, mọi ngưỡng | Kiểm tra độ vững theo ngưỡng 0,10 / 0,27 |
| `so_sanh_cap_voi_M0b.csv` | So M1 với M0b theo từng cặp seed, kèm kiểm định Wilcoxon | Câu "M1 hơn/kém M0b có ý nghĩa thống kê không" |
| `cau_hinh_lan_chay.json` | Toàn bộ thiết lập, phiên bản thư viện, mã băm file dữ liệu | Phụ lục, tái lập |

**Ý nghĩa các cột (nhắc lại ngắn):**
- **Thô**: so lúc vụ cháy thật kết thúc (bước 122, tức 01:53 ngày 22/2). Lẫn cả lỗi tốc độ lẫn lỗi hình dạng.
- **Đồng DT** (đồng diện tích): so lúc diện tích mô phỏng vừa đạt diện tích thật. Chỉ còn lỗi hình dạng.
- **Sørensen, Jaccard, Kappa**: 1 là khớp hoàn hảo, càng thấp càng lệch.
- **SS vs M0a / vs M0b** (điểm kỹ năng): dương là tốt hơn mô hình tham chiếu, âm là kém hơn.
- **Giờ đạt DT thật**: mô hình cần bao nhiêu giờ để cháy được 204 ha. Dùng cho hiệu chỉnh bước 2 (tốc độ).
- **Lệch hướng tâm**: góc giữa hướng "điểm phát cháy → tâm vùng mô phỏng" và "điểm phát cháy → tâm vùng cháy thật". Gần 0 là đúng hướng.

---

## 5. Đọc code: script làm gì, theo thứ tự

| Hàm | Việc |
|---|---|
| `khoi_tao_chung()` | Nạp `1_MODULE.py`, môi trường, thời tiết, vùng cháy thật. Đặt đám cháy ban đầu bán kính 3 ô tại ô (247, 253), giống cách app khởi tạo. |
| `mo_phong(mo_hinh, seed)` | **Một lần chạy.** Mỗi bước 30 phút: lấy thời tiết ở giữa bước, gọi `run_ca_step_vectorized()` với 3 hệ số k của mô hình đó, ghi lại bước mà mỗi ô bắt đầu cháy. Chạy đến hết vụ cháy thật, và chạy tiếp nếu chưa đạt diện tích thật. |
| `tinh_chi_so(sim, obs)` | Đếm a (trùng), b (dư), c (sót), d (cùng không cháy), rồi tính Sørensen, Jaccard, Kappa, sai số diện tích, lệch hướng. |
| `danh_gia_mot_lan()` | Từ một lần chạy, lấy 2 khung: thô (bước 122) và đồng diện tích (bước đầu tiên đủ diện tích), tính chỉ số cho cả 3 ngưỡng dNBR. |
| `vong_tron_dong_dien_tich()` | Dựng M0a: chọn đúng số ô bằng diện tích thật, gần điểm phát cháy nhất. |
| `main()` | Chạy mọi (mô hình, seed), tính điểm kỹ năng, so cặp, độ hội tụ, ghi bảng và vẽ hình. |

Chỗ nên đọc kỹ nhất để hiểu mô hình: vòng lặp trong `mo_phong()` và hàm `tinh_chi_so()`.

---

## 6. Bài tập tự làm (nên làm, mỗi bài vài phút)

**Bài 1. Vì sao 100 lần là đủ?**
Chạy `--seeds 10`, rồi `--seeds 30`, mở `hinh_3_hoi_tu.png` của từng lần. Đường trung bình ổn định từ khoảng bao nhiêu lần chạy? Xem thêm dòng cuối màn hình "Số lần chạy cần để nửa KTC95 của Sørensen <= 0,01".

**Bài 2. Gió hay dốc làm M1 lệch? (xem trước phần "bỏ thành phần")**
Trước khi chạy, hãy đoán: bỏ gió thì mô hình tốt lên hay tệ đi? Bỏ dốc thì sao? Rồi chạy:
```
python 3_chay_nhieu_lan.py --seeds 100 --workers 4 --out chan_doan --bien-the "M1_chi_doc:k_wind=0,k_wind_up=0" "M1_chi_gio:k_slope=0"
```
`M1_chi_doc` là M1 chỉ giữ dốc (tắt gió), `M1_chi_gio` là M1 chỉ giữ gió (tắt dốc). So cột Sørensen (đồng DT) và Lệch hướng tâm của 4 mô hình.

**Bài 3. Gió tái phân tích thổi về đâu?**
Mở `thoi_tiet_hoang_lien.csv`, xem cột `wind_deg` từ 19/2 đến 22/2. Quy ước là hướng gió **thổi từ**. Gió thổi lửa về hướng nào? So với hướng lan 117° của FIRMS (`huong_lan.csv`).

---

## 7. Viết vào báo cáo 28/11 (điền số của bạn vào chỗ trống)

> **Thiết kế.** Chúng em kiểm chứng mô hình CA của sản phẩm trên vụ cháy Hoàng Liên (19–22/2/2024), so với vùng cháy dNBR Sentinel-2 (ngưỡng 0,20, 204 ha). Ba mô hình được so sánh: M0a là vòng tròn cùng diện tích quanh điểm phát cháy, M0b là CA của sản phẩm khi tắt gió và dốc, M1 là CA của sản phẩm với hệ số gốc. Mỗi mô hình CA chạy 100 lần (seed 1 đến 100) với thời tiết lịch sử theo giờ. Chỉ số được tính ở hai khung: lúc vụ cháy thật kết thúc (chỉ số thô) và lúc diện tích mô phỏng bằng diện tích thật (chỉ số chuẩn hóa theo diện tích, theo Filippi và cộng sự, 2014).
>
> **Kết quả sơ bộ.** Ở khung thô, M1 cháy ___ ± ___ ha, gấp ___ lần thực tế, Sørensen ___. Ở khung đồng diện tích, Sørensen của M0a, M0b, M1 lần lượt là ___, ___, ___. Điểm kỹ năng của M1 so với M0a là ___, so với M0b là ___. M1 cho kết quả tốt hơn M0b ở ___/100 cặp seed (Wilcoxon p = ___).
>
> **Nhận định.** (Viết theo kết quả của bạn và bài tập 2: thành phần nào giúp, thành phần nào làm lệch, và vì sao điều đó dẫn tới bước hiệu chỉnh tiếp theo.)
>
> **Hạn chế.** Mới kiểm chứng trên một vụ cháy; mô hình không có lực lượng chữa cháy (thực tế gần 450 người); thời tiết lấy tại một điểm tái phân tích nên không thể hiện gió địa phương trong thung lũng; ảnh sau cháy chụp ngày 6/3, cách vụ cháy 2 tuần; vị trí phát cháy lấy theo tâm 3 điểm VIIRS đầu tiên (điểm ảnh khoảng 375 m).

---

## 8. Nếu gặp lỗi

| Lỗi | Cách sửa |
|---|---|
| `FileNotFoundError: Không tìm thấy ...` | Đặt file dữ liệu cạnh script hoặc trong `research/`, hoặc thêm `--data-dir đường/dẫn/thư/mục` |
| `ModuleNotFoundError: No module named ...` | `pip install` tên thư viện đó |
| Lỗi liên quan đến tiến trình song song (thường trên Windows) | Bỏ `--workers 4` |
| Chạy quá chậm | Thêm `--workers 4`, hoặc thử trước với `--seeds 30` |
| Không muốn file lớn | Thêm `--khong-luu-thoi-gian-den` (bỏ file thời điểm cháy từng lần chạy, khoảng 2 MB) |

---

## 9. Đáp án để đối chiếu (đọc **sau khi** bạn đã tự chạy)

Mình đã chạy đúng script này với seed 1 đến 100. Cùng seed và cùng dữ liệu thì số của bạn phải gần như trùng (có thể lệch ở chữ số thứ 3 nếu khác phiên bản thư viện).

**Bảng chính (dNBR 0,20):**

| | M0a | M0b | M1 |
|---|---|---|---|
| Diện tích thô (ha) | không áp dụng | 1137,9 ± 59,0 | 630,0 ± 89,3 |
| Sørensen thô | không áp dụng | 0,231 ± 0,010 | 0,175 ± 0,034 |
| Sørensen đồng DT | 0,389 | 0,355 ± 0,024 | 0,270 ± 0,032 |
| Kappa đồng DT | 0,298 | 0,257 ± 0,027 | 0,161 ± 0,036 |
| Giờ đạt 204 ha | không áp dụng | 26,2 ± 0,9 | 31,0 ± 4,2 |
| Lệch hướng tâm (độ) | không áp dụng | −47,8 ± 62,9 | −100,5 ± 19,3 |
| SS Sørensen so với M0a | | −0,057 | −0,195 |
| SS Sørensen so với M0b | | | −0,131 |

- M1 tốt hơn M0b chỉ ở 1/100 cặp seed (khung đồng diện tích, Wilcoxon p < 0,0001).
- Số lần chạy cần để nửa khoảng tin cậy 95% của Sørensen dưới 0,01: M0b 29, M1 35. Vậy 100 lần là dư.
- Thứ tự M0a > M0b > M1 giữ nguyên ở cả 3 ngưỡng dNBR.

**Bài tập 2 (100 seed):** `M1_chi_doc` (chỉ dốc) đạt Sørensen đồng DT 0,414 ± 0,038, cao hơn cả M0a, tốt hơn M0b ở 88/100 cặp seed, lệch hướng chỉ 2,6 ± 17,9°. `M1_chi_gio` (chỉ gió) chỉ đạt 0,192 ± 0,046, lệch hướng −114,6 ± 7,9°. Nghĩa là thành phần dốc có ích, còn thành phần gió (gió tái phân tích thổi từ hướng khoảng 212°, tức từ phía Tây Nam, nên thổi tới hướng khoảng 32°) đẩy đám cháy mô phỏng lệch về phía Đông Bắc: ở khung đồng diện tích, tâm vùng cháy của M1 nằm ở hướng khoảng 48°, của `M1_chi_gio` khoảng 35° (gần đúng hướng gió thổi tới), trong khi tâm vùng cháy thật nằm ở hướng 149° (Nam Đông Nam), cách điểm phát cháy 760 m. Vùng cháy thật trung bình cao hơn điểm phát cháy khoảng 140 m (1.856 m so với 1.716 m), phù hợp với việc lửa leo dốc. Đây là kết quả trên **một** vụ cháy và cần ghi rõ như vậy.

---

*Script và hướng dẫn soạn với hỗ trợ của Claude (Anthropic). Tài liệu tham khảo cho quy tắc đồng diện tích và các chỉ số Sørensen, Jaccard, Kappa: Filippi, J.-B., Mallet, V., Nader, B. (2014). Evaluation of forest fire models on a large observation database. Natural Hazards and Earth System Sciences, 14(11), 3077. https://doi.org/10.5194/nhess-14-3077-2014*
