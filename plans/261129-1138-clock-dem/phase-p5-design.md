# P5 và P5′: thiết kế và kết quả kiểm tra CPU

Ngày 2026-11-29. Thuộc [kế hoạch Clock-DEM](plan.md), mục 6, P5. Script: `.amp/in/clockdem/p05_window.py`, `p05b_event.py` (không commit); log: `p05_w32.log`, `p05_arc.log`, `p05_arcD.log`, `p05b.log`.

**Trạng thái:** P5 đã bỏ. P5′ cũng không đạt cổng CPU (mục 6), nhưng kiểm tra đó không thấy ảnh; quyết định dời tới khi có trace gripper của vòng A (mục 7).

**Kết luận ngắn:** P5 như đã đề ra không đạt kiểm tra CPU trên sweep6. Phân rã "đường không phụ thuộc tốc độ + tiến độ cuối ρ" không ngoại suy theo tốc độ tốt hơn việc dự đoán chunk trực tiếp, kể cả khi cho biết ρ đúng.

## 1. Giả thuyết P5

P0.2 cho thấy trong một họ task, tốc độ băng làm đổi thời lượng episode nhưng gần như không đổi độ dài đường. Giả thuyết: **hình học của đường không phụ thuộc tốc độ; tốc độ chỉ quyết định một chunk đi được bao xa trên đường đó.** Nếu đúng, đầu ra có thể tách thành:

- **đường Q(s)** dự đoán từ quan sát, không cần tốc độ (nên ngoại suy được);
- **tiến độ cuối ρ** của chunk 16 bước, phụ thuộc tốc độ (ví dụ affine theo v);
- **đồng hồ φ** trong chunk, chunk = Q(ρ·φₕ).

Kiểm tra tương ứng: huấn luyện ở 0,15–0,35 m/s, đánh giá ở 0,10 và 0,40 m/s.

## 2. Thử nghiệm thu nhỏ

MLP 2 lớp (512) trên state + họ task, 4.000 bước, 3 seed. Train: các episode có 0,15 ≤ |v| ≤ 0,35 (26.708 cửa sổ). Test: các episode giữ lại trong khoảng (5.821), chậm < 0,13 (7.589), nhanh > 0,37 (3.981). Báo cáo RMS của arm / gripper trên chunk 16 bước (đơn vị chuẩn hóa).

| Mô hình              | Cách ra chunk                                                                  |
| -------------------- | ------------------------------------------------------------------------------ |
| direct               | state + v → chunk                                                              |
| decomp               | state → đường (không có v); state + v → ρ; đồng hồ đều trong [0, ρ]            |
| decomp + v           | như trên, nhưng đường cũng nhận v                                              |
| oracle ρ (+ đồng hồ) | đường dự đoán, ρ đúng của demo (và đồng hồ đúng): cận dưới của sai số do đường |

Ba cách định nghĩa đường:

1. **Cửa sổ thời gian:** 32 frame, tiến độ chuẩn hóa theo cửa sổ.
2. **Cung tuyệt đối, D = p95:** đường lấy mẫu trên một độ dài cung cố định D = 5,43 (p95 độ dài cung của chunk); ρ = cung của chunk / D.
3. **Cung tuyệt đối, D = 1,5 × p99:** D = 9,19, để chunk nhanh không bị cắt (dưới 0,01% bị cắt).

## 3. Kết quả

**ρ có mang tốc độ không** (r(ρ, v) theo họ task):

| Đường            | AppleGrasp | DivertPick | FruitDrop | HexSocket | NamedPick | PickPlace |
| ---------------- | ---------- | ---------- | --------- | --------- | --------- | --------- |
| Cửa sổ thời gian | +0,13      | +0,10      | +0,16     | +0,42     | +0,13     | +0,08     |
| Cung tuyệt đối   | +0,31      | +0,45      | +0,46     | +0,27     | +0,29     | +0,16     |

Với cửa sổ thời gian, tốc độ kéo giãn cả cửa sổ nên tỉ lệ ρ gần như không đổi. Cung tuyệt đối đưa tốc độ vào ρ, đúng như thiết kế.

**Độ trung thực** (p99 sai số lớn nhất khi tái tạo chunk từ đường cubic, ngưỡng P0.1 là 0,1):

| Đường                     | L = 12 | L = 16 | L = 20 |
| ------------------------- | ------ | ------ | ------ |
| Cửa sổ thời gian 32 frame | 0,164  | 0,133  | 0,119  |
| Cung, D = 1,5 × p99       | 0,211  | 0,156  | 0,129  |

Chunk chỉ chiếm khoảng 31% đường, nên cần L ≥ 24 để đạt ngưỡng.

**Ngoại suy theo tốc độ** (arm / gripper, trung bình 3 seed; cung tuyệt đối D = 1,5 × p99; hai cách kia cho cùng xếp hạng):

| Mô hình                  | Trong khoảng      | Chậm < 0,13           | Nhanh > 0,37      |
| ------------------------ | ----------------- | --------------------- | ----------------- |
| **direct**               | **0,187** / 0,307 | 0,269 / 0,343         | **0,248** / 0,350 |
| decomp (ρ affine theo v) | 0,231 / 0,351     | 0,277 / 0,347         | 0,308 / 0,380     |
| decomp (ρ MLP)           | 0,230 / 0,351     | 0,270 / 0,350         | 0,308 / 0,373     |
| decomp + v               | 0,216 / 0,348     | 0,284 / 0,348         | 0,295 / 0,399     |
| oracle ρ, đồng hồ đều    | 0,229 / 0,334     | **0,256** / 0,326     | 0,305 / 0,354     |
| oracle ρ + đồng hồ demo  | 0,208 / **0,209** | **0,252** / **0,253** | 0,273 / **0,234** |

Sai số ρ dự đoán: 0,045 trong khoảng, 0,056–0,069 ngoài khoảng.

**Đọc kết quả:**

- **Phân rã thua direct ở mọi ô, trừ hòa ở phía chậm.** Thêm prior affine theo v cho ρ cũng không giúp.
- **Lỗi nằm ở đường, không ở ρ.** Ngay cả với ρ đúng, đường dự đoán vẫn thua direct ở phía nhanh (0,305 so với 0,248). Vậy hình học của đường _có_ phụ thuộc tốc độ. Giải thích hợp lý: trên băng chuyền, điểm gặp vật dời theo tốc độ, nên đường đi tới vật khác nhau. P0.2 chỉ cho thấy _độ dài_ đường gần như không đổi, không cho thấy _hình dạng_ đường không đổi.
- **Tín hiệu nhất quán duy nhất là thời điểm gripper.** Đồng hồ demo hạ RMS gripper từ 0,33–0,35 xuống 0,21–0,25 ở cả ba vùng tốc độ, kể cả ngoài khoảng huấn luyện.

## 4. Thiết kế P5 (lưu lại, không cài)

Nếu sau này dữ liệu khác cho thấy đường thật sự không phụ thuộc tốc độ:

- **Biểu diễn:** đường cubic trên cung tuyệt đối [0, D], D = 1,5 × p99 độ dài cung chunk, L = 24 điểm điều khiển, lấy từ 32 mẫu đều theo cung (head có 32 token, hoặc 16 token + phép chiếu cố định như E3). ρ = σ(a(h) + b(h)·v) với sàn 10⁻³. Đồng hồ trong chunk như E4 (K = 5). Chunk = Q(ρ·φₕ).
- **MeanFlow:** đích vẫn là chunk 16 bước; head trả u = (z − x̂)/max(t, t_floor). Loss tại điểm cuối: MSE chunk; căn chỉnh đường với 32 mẫu của demo trên [0, D]; (ρ − ρ\*)²; căn chỉnh đồng hồ.
- **Dữ liệu:** `action_delta_indices` kéo tới 64 frame tương lai để tính đường đích; frame sau cuối episode giữ bằng hành động cuối.
- **Cờ:** `curve_domain` (`chunk` / `arc`), `curve_arc_length`, `end_progress` (`fixed` / `free`), `end_progress_speed_affine`, `window_align_weight`, `rho_align_weight`.
- **Thí nghiệm:** split ngoại suy (huấn luyện 0,15–0,35, đánh giá 0,10 / 0,20 / 0,30 / 0,40) cho E2, E3 và P5, 1 seed rồi 3 seed. Khoảng 27 GPU-giờ một vòng.

Cổng CPU của thiết kế này: decomp + oracle ρ phải hơn direct ở cả hai phía ngoài khoảng. Kết quả mục 3 không đạt ở phía nhanh, và decomp với ρ dự đoán không đạt ở cả hai phía.

## 5. Đề xuất thay thế: P5′, đồng hồ theo sự kiện gripper

Lợi ích lớn và bền theo tốc độ nằm ở **thời điểm sự kiện** (đóng/mở gripper) bên trong chunk, không ở hình học đường. Đồng hồ K = 5 nút của E4 quá thô để đặt một bước nhảy gripper đúng frame.

**Ý tưởng:** head dự đoán thêm thời điểm sự kiện τ ∈ [0, H] (hoặc "không có sự kiện trong chunk") và đồng hồ được dựng có một nút dày đặc quanh τ. Gripper giải mã như một bước trơn tại τ thay vì nội suy theo đường cong. Trên băng chuyền, τ chính là "lúc vật tới".

**Cổng CPU:** τ dự đoán thu được ít nhất một nửa khoảng cách gripper của oracle (0,307 → 0,209 trong khoảng), và giữ được ngoài khoảng.

## 6. Kết quả kiểm tra CPU của P5′

Cùng split và MLP như mục 2.

**Thống kê:** gripper đổi trạng thái trong đúng 1 frame (bước nhảy cứng), khoảng 1,2 sự kiện mỗi episode, 17,6% chunk chứa sự kiện; HexSocket không có sự kiện nào.

**RMS gripper** (tất cả chunk / chỉ chunk có sự kiện, trung bình 3 seed):

| Mô hình                                        | Trong khoảng          | Chậm < 0,13           | Nhanh > 0,37      |
| ---------------------------------------------- | --------------------- | --------------------- | ----------------- |
| direct (16 giá trị gripper)                    | **0,307** / **0,594** | **0,314** / **0,735** | 0,360 / 0,616     |
| sự kiện, bậc tại argmax τ                      | 0,352 / 0,703         | 0,362 / 0,902         | 0,393 / 0,708     |
| sự kiện, bậc kỳ vọng theo P(τ)                 | 0,312 / 0,615         | 0,338 / 0,836         | **0,350** / 0,621 |
| oracle τ, mức dự đoán                          | 0,222 / 0,327         | 0,264 / 0,557         | 0,285 / 0,368     |
| oracle τ và mức (độ trung thực của bộ giải mã) | 0,050 / 0,117         | 0,040 / 0,117         | 0,055 / 0,117     |

Sai số τ trung bình 2,9 frame trong khoảng, 4,7 phía chậm, 2,9 phía nhanh; bỏ sót 17%, 37% và 16% sự kiện.

**Cổng không đạt:** τ dự đoán không thu được phần nào của khoảng cách tới oracle (cần ≤ 0,265 trong khoảng; đạt 0,312). Bộ giải mã bậc thang thì tốt (0,05), nên giới hạn nằm ở việc **biết khi nào** sự kiện xảy ra, không ở cách biểu diễn.

**Giới hạn:** MLP chỉ thấy state 8 chiều, họ task và tốc độ, không thấy vật trên băng. Thời điểm gắp phụ thuộc vị trí vật, thứ chỉ có trong ảnh. Kiểm tra này không phân biệt được "đầu sự kiện vô ích" với "đầu sự kiện cần thông tin thị giác". (Giới hạn này cũng áp dụng cho P5, nhưng ở đó cả oracle ρ cũng không cứu được đường, nên kết luận bỏ P5 vẫn giữ.)

## 7. Hướng tiếp theo

Không cài P5′ lúc này. Quyết định dựa trên policy thị giác thật của vòng A:

1. Ghi trace gripper trên FruitDrop (`TRACE` của `serve_policy.py`) và đo sai lệch bước nhả so với expert (74 / 52 / 42 / 38 bước), cùng tỉ lệ episode thất bại do gripper.
2. Nếu lệch thời điểm gripper là nguyên nhân thất bại chính, cài P5′ làm một nhánh GPU.
3. Nếu không, dừng hướng đồng hồ sự kiện.

Cập nhật sau vòng A: FruitDrop gần bão hòa ở mọi nhánh (79–80/80) và HexSocket không có sự kiện gripper, nên thời điểm gripper không phải nguyên nhân thất bại chính trên sweep6. P5′ chưa được kích hoạt.
