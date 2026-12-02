# Clock-DEM: cải tiến SECD bằng đồng hồ đơn điệu trên DEM và chunk dạng đường cong

Viết ngày 2026-11-29 (đề xuất ban đầu, trước khi cài đặt). Nối tiếp [bản review SECD](../reports/secd-review-261129-1038-secd-arxiv-2609-23305.md). Kế hoạch chi tiết và kết quả: [plan.md](plan.md). Tại thời điểm viết, chưa có policy nào được huấn luyện trên sim hay robot, và chưa có gì trong repo bị thay đổi; hai kiểm tra ở mục 3 chạy trên CPU.

## 1. Kết luận

**Đề xuất.** Đặt đường cong + đồng hồ đơn điệu của SECD vào head MeanFlow của DEM. Head xuất thẳng chunk sạch đã giải mã qua đồng hồ; loss MeanFlow tính trên chunk đó, nên một loss huấn luyện cả đường cong lẫn đồng hồ, giống vai trò của drifting trong SECD. Suy luận vẫn là một lần gọi mạng.

Bốn điều hai kiểm tra cho thấy:

1. **Cơ chế chạy được.** Loss MeanFlow (có JVP) đi xuyên qua bộ giải mã đường cong–đồng hồ, huấn luyện ổn định trên 3 seed, không có bước nào NaN.
2. **Đồng hồ chưa phải nguồn lợi ích chính trên dữ liệu NexArm.** Ở cùng loss, thêm đồng hồ học không đổi sai số tay và chỉ giảm sai số gripper 2–6%. Hai thay đổi lớn hơn nhiều là xuất chunk sạch thay vì vận tốc, và thêm MSE trên hành động. Điều này khớp với phát hiện ở bản review: phần lớn lợi ích của SECD đến từ MSE.
3. **Đồng hồ của SECD làm chunk giật.** Với 15 bước tăng tự do, chunk giật gấp 1,2–1,9 lần demo, so với 0,35 lần khi dùng đồng hồ đều. Đồng hồ cần được tham số hóa trơn; đây là một chỗ sửa cụ thể so với SECD.
4. **Phần mới còn lại hẹp.** SOAR (23/11/2026) đã làm MeanFlow xuất chunk sạch có cấu trúc thời gian (theo DCT). Vela đã làm spline có độ phủ thời gian thích nghi trong VLA. Khe còn mở là cấu trúc _theo miền thời gian_ (đồng hồ) trên task có ràng buộc thời gian.

**Hệ quả.** Xây theo bậc thang (mục 6): hai bậc đầu rẻ và nhiều khả năng có lợi; đồng hồ chỉ nên được kết luận trên task băng chuyền của SWEEP-Bench, nơi thời gian thật sự quyết định thành công. Stack bowls là task tĩnh, nên kết quả ở điểm 2 không loại trừ đồng hồ có ích ở đó.

## 2. Thiết kế

### 2.1 Công thức

DEM hiện tại: head nhận chunk nhiễu z (H × A) và xuất vận tốc trung bình u; mẫu một bước là ε − u(ε, 0, 1).

Clock-DEM giữ nguyên ba tháp của DEM và objective MeanFlow, chỉ đổi đầu ra của head:

- **Đầu ra:** L điểm điều khiển C (L × A) và các logit đồng hồ v.
- **Đồng hồ:** φ = tổng tích lũy của các bước tăng dương, φ₀ = 0, đơn điệu theo cấu trúc.
- **Giải mã:** x̂ = B(φ) · C, với B là cơ sở B-spline cubic đều (đã có trong `uniform_spline.py`).
- **Nối vào MeanFlow:** u = (z − x̂) / t. Với cách viết này, mẫu một bước ε − u(ε, 0, 1) chính là x̂, tức chunk luôn nằm trên họ đường cong–đồng hồ.

Vì head vẫn trả về u, `MeanFlowObjective` trong gói `dem` (đang ghim theo commit) dùng lại nguyên vẹn, kể cả `sample`.

### 2.2 Năm chỗ khác SECD

| #   | SECD                                                                    | Clock-DEM                                                     | Lý do                                                                                                          |
| --- | ----------------------------------------------------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| 1   | Drifting, K = 8 ứng viên mỗi quan sát, U-Net                            | MeanFlow của DEM, một JVP mỗi bước                            | Dùng lại model nhỏ đã chạy được trong repo; so sánh tốc độ với SECD chưa đo                                    |
| 2   | Đường tuyến tính từng đoạn, L = H = 16                                  | Cubic, L = 8 (sau P0.1: L = 12)                               | Ở L = H đồng hồ thừa về mặt biểu diễn (đồng hồ đều đã cho Â = C). Ở L < H đồng hồ mới có việc để làm (mục 3.1) |
| 3   | 15 bước tăng tự do                                                      | Đồng hồ trơn: tích phân của một hồ sơ tốc độ dương có 4–6 nút | Đồng hồ tự do làm chunk giật (mục 3.2)                                                                         |
| 4   | φ kết thúc tại 1: đồng hồ không đổi được quãng đường đi hết trong chunk | Đường cong phủ cửa sổ dài hơn H; tiến độ cuối ρ là đầu ra     | Cho đồng hồ quyền quyết định _nhanh hay chậm_, thứ task băng chuyền cần                                        |
| 5   | Ablation gỡ nhiều thứ cùng lúc                                          | Mỗi thành phần là một cờ cấu hình                             | Trả lời câu hỏi quy kết mà SECD để ngỏ                                                                         |

Chỗ 3 và 4 là thiết kế, chưa được kiểm tra lúc viết. Chỗ 4 (P5) sau đó không đạt kiểm tra CPU: xem [phase-p5-design.md](phase-p5-design.md).

### 2.3 Thay đổi trong repo (đề xuất lúc viết)

Tất cả nằm trong `policies/lerobot_policy_dem/`:

- **`curve_clock.py` (mới):** cơ sở cubic, đồng hồ từ logit, đồng hồ đích của demo (Eq. 7–8 của SECD), hàm giải mã.
- **`head_dem.py`:** lớp con `CurveClockHead(GlobalCondMeanFlowHead)`. Một ma trận cố định gộp H token thành L điểm điều khiển; `forward` trả về u = (z − x̂) / t. Lớp xuất bắt đầu từ 0, nên đồng hồ ban đầu là đồng hồ đều.
- **`configuration_dem.py`:** `action_param`, `curve_ctrl_points`, `clock_knots`, `action_mse_weight`, `clock_align_weight`.
- **`modeling_dem.py`:** các loss phụ trong `forward`.
- **Test:** mặc định không đổi; JVP qua bộ giải mã; đồng hồ khởi tạo đều; lưu/nạp checkpoint.
- **`experiments/2611xx-dem-clock-ladder/`:** README và config cho bậc thang ở mục 6 (sau này là `experiments/261129-dem-clock-sweep6/`).

## 3. Hai kiểm tra đã chạy

Dữ liệu: `outputs/datasets/nexarm_stack_bowls_sim_real` (464 episode, 166.375 frame, 20 fps), hành động z-score, chunk H = 16. Script và log ở `.amp/in/clockdem/` (không commit).

### 3.1 Độ trung thực của biểu diễn (không huấn luyện)

Với mỗi chunk demo: dựng đích, giải mã lại, đo sai số. Đồng hồ ở đây là đồng hồ tính từ chính chunk demo, tức cận trên của mọi đồng hồ dự đoán. 12.000 chunk, 20% có sự kiện gripper.

| Biểu diễn                                              | Số tham số | RMS tay | RMS gripper | Sai số lớn nhất, p99 |
| ------------------------------------------------------ | ---------- | ------- | ----------- | -------------------- |
| Đích của SECD (tuyến tính, L = 16)                     | 111        | 0,0041  | 0,0065      | 0,047                |
| Cubic L = 8, đồng hồ đều                               | 48         | 0,0034  | 0,0388      | 0,415                |
| Cubic L = 8, đồng hồ W = I                             | 63         | 0,0032  | 0,0032      | 0,039                |
| Cubic L = 8, đồng hồ chỉ tính tay (gripper trọng số 0) | 63         | 0,0028  | 0,0616      | 0,997                |
| Cubic L = 12, đồng hồ đều                              | 72         | 0,0014  | 0,0141      | 0,179                |
| Cubic L = 8, đồng hồ W = I, nhiễu 10% trên bước tăng   | 63         | 0,0117  | 0,0126      | 0,315                |

Đơn vị là độ lệch chuẩn của từng kênh (tay 239–457 tick, gripper 745 tick).

- **Đồng hồ nén được:** 63 số tái tạo chunk tốt ngang đích 111 số của SECD.
- **Toàn bộ lợi ích nằm ở gripper:** đồng hồ giảm sai số gripper 12 lần so với đồng hồ đều ở L = 8; sai số tay gần như không đổi.
- **Không nên bỏ gripper khỏi metric của đồng hồ:** làm vậy sai số gripper còn tệ hơn đồng hồ đều. Điều này sửa lại gợi ý "giảm trọng số gripper" trong bản review.
- **Sai số trung bình ở mọi dòng đều nhỏ** (0,004 z ≈ 1,3 tick ≈ 0,12°), nhỏ hơn nhiều so với sai số dự đoán của policy. Biểu diễn không phải nơi tạo khác biệt; nếu có lợi ích thì nó đến từ việc học.
- **Lo ngại số 2 của bản review đính kèm** (đích của SECD làm méo hành động) không đáng kể trên dữ liệu này.

### 3.2 Thử nghiệm huấn luyện nhỏ

MLP 3 lớp, điều kiện chỉ là state (không ảnh), 5.000 bước, 3 seed, đánh giá trên 4.000 chunk của các episode giữ lại. Số là trung bình ± độ lệch giữa seed, đơn vị z.

| Biến thể                                   | RMS tay       | RMS gripper   | Độ giật / demo | Tương quan đồng hồ với demo |
| ------------------------------------------ | ------------- | ------------- | -------------- | --------------------------- |
| DEM hiện tại (xuất vận tốc)                | 0,618 ± 0,005 | 0,996 ± 0,009 | 114            | –                           |
| Xuất chunk sạch                            | 0,473 ± 0,006 | 0,893 ± 0,004 | 0,38           | –                           |
| Đường cong L = 8, đồng hồ đều              | 0,473 ± 0,003 | 0,878 ± 0,005 | 0,36           | –                           |
| Đường cong + đồng hồ học                   | 0,469 ± 0,001 | 0,858 ± 0,006 | 1,71           | 0,04                        |
| Xuất chunk sạch + MSE                      | 0,397 ± 0,006 | 0,764 ± 0,011 | 0,38           | –                           |
| Đường cong, đồng hồ đều + MSE              | 0,392 ± 0,004 | 0,753 ± 0,013 | 0,35           | –                           |
| Đường cong + đồng hồ học + MSE             | 0,391 ± 0,003 | 0,729 ± 0,007 | 1,85           | 0,03                        |
| Đường cong + đồng hồ + căn chỉnh kiểu SECD | 0,400 ± 0,006 | 0,708 ± 0,007 | 1,24           | 0,19                        |

So sánh có nghĩa là giữa các dòng _cùng loss_:

- **Đồng hồ so với đồng hồ đều:** tay không đổi; gripper giảm 2% (không MSE), 3% (có MSE), 6% (căn chỉnh SECD).
- **Đường cong 48 số so với chunk 96 số:** không mất gì.
- **Đồng hồ không neo học một quy ước khác hẳn arc-length** (tương quan 0,03–0,04). Ngay cả khi có loss căn chỉnh, tương quan chỉ 0,19, và đồng hồ dự đoán gần đều hơn nhiều so với demo (KL 0,12 so với 0,59). Đây là dấu hiệu MSE theo điểm kéo đồng hồ về trung bình.
- **Đồng hồ làm chunk giật hơn** 3,5–5 lần so với đồng hồ đều.

### 3.3 Giới hạn của hai kiểm tra

- **Sai số chunk, không phải thành công task.** RMS tới demo ưu ái MSE theo cấu trúc, nên chênh lệch "có MSE / không MSE" không nói gì về thành công.
- **Model thiếu khớp.** Không ảnh, 5.000 bước; sai số gripper vẫn gần 1 độ lệch chuẩn. Khoảng cách giữa xuất vận tốc và xuất chunk sạch có thể co lại ở quy mô huấn luyện của DEM; DEM gốc xuất vận tốc và vẫn đạt 55,6% trên RoboCasa.
- **Task tĩnh.** Đây là nơi ta đã dự đoán đồng hồ ít tác dụng.

## 4. Bài đã có

Phạm vi tìm: arXiv API, ngày 2026-11-29, 9 truy vấn. Đọc abstract; riêng SOAR đọc thêm phần giới thiệu và đầu phần phương pháp. Mọi câu "chưa thấy" chỉ đúng trong phạm vi này.

| Bài                                                                                                                          | Đã làm                                                                                                                                               | Còn lại cho Clock-DEM                                                                      |
| ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [SOAR 2611.30363](https://arxiv.org/abs/2611.30363)                                                                          | MeanFlow xuất chunk sạch, cấu trúc thời gian theo DCT, loss trên hành động và loss tại điểm cuối. Đánh giá trên Adroit, Meta-World, LIBERO, RoboTwin | Cấu trúc theo miền thời gian (đồng hồ); task có ràng buộc thời gian. SOAR phải là baseline |
| [Vela 2610.05230](https://arxiv.org/abs/2610.05230)                                                                          | VLA với hành động spline có độ phủ thời gian phụ thuộc chuyển động                                                                                   | Sinh một bước; đồng hồ đơn điệu tách riêng; model nhỏ                                      |
| [Pixel MeanFlow 2601.22158](https://arxiv.org/abs/2601.22158)                                                                | Nguyên tắc "không gian đầu ra và không gian loss tách nhau": mạng xuất x, loss ở không gian vận tốc                                                  | Là công cụ ta dùng                                                                         |
| [B-spline Policy 2607.09648](https://arxiv.org/abs/2607.09648), [Spline Policy 2606.07386](https://arxiv.org/abs/2606.07386) | Chunk là tham số spline; nút thích nghi đóng vai trò nghịch đảo của đồng hồ                                                                          | Loss sinh trên hành động đã giải mã                                                        |
| [DEM 2609.18374](https://arxiv.org/abs/2609.18374)                                                                           | Ba tháp tách rời, head MeanFlow, 6,1 ms mỗi lần gọi trên máy của tác giả                                                                             | Nền tảng                                                                                   |
| [K-MF 2610.00864](https://arxiv.org/abs/2610.00864), [RMFP 2609.30127](https://arxiv.org/abs/2609.30127)                     | MeanFlow một bước cho policy, không có cấu trúc thời gian                                                                                            | –                                                                                          |

Chưa thấy bài nào kết hợp MeanFlow với time warp, đồng hồ hay spline trong cs.RO.

## 5. Giả thuyết, giải thích cạnh tranh và dự đoán

Cả ba đều là ứng viên lúc viết.

| Giả thuyết                                                       | Dự đoán                                                                                                                          | Giải thích cạnh tranh và đối chứng                                                                                                          | Kết quả bác bỏ                                                                                                                      |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| H1. Đồng hồ theo quan sát giúp trên task có ràng buộc thời gian  | Trên băng chuyền, đường cong + đồng hồ thắng đường cong + đồng hồ đều ở cùng loss                                                | Lợi ích do MSE (cả hai nhánh cùng có MSE). Một lịch trung bình là đủ (nhánh đồng hồ toàn cục). Nhiễu seed (≥ 3 seed, cùng episode đánh giá) | Chênh lệch nằm trong độ phân tán giữa seed; hoặc thay đồng hồ dự đoán bằng đồng hồ trung bình lúc suy luận mà thành công không giảm |
| H2. Tách đường–đồng hồ giúp khái quát sang tốc độ băng chưa thấy | Huấn luyện 4 tốc độ, đánh giá 9 tốc độ còn lại: nhánh đồng hồ có tiến độ cuối tự do giảm ít hơn chunk thô có cùng đầu vào tốc độ | Điểm chặn dịch theo tốc độ nên đường cũng đổi, không riêng thời gian                                                                        | Hai nhánh giảm như nhau                                                                                                             |
| H3. Xuất chunk sạch và MSE cho phần lớn lợi ích                  | Hai bậc đầu của bậc thang chiếm phần lớn mức tăng so với DEM gốc                                                                 | Chỉ đúng khi huấn luyện ngắn                                                                                                                | Ở 50k bước, DEM gốc ngang các bậc này                                                                                               |

Bằng chứng nền cho H2: trên SWEEP-Bench, cho policy biết tốc độ băng thật đã nâng thành công từ 7,7% lên 29,1% (20 task, 4 tốc độ, policy B-spline).

## 6. Thí nghiệm theo thứ tự

Trên 5 task băng chuyền × 4 tốc độ của SWEEP-Bench (mốc của policy B-spline: 18,5% và 33,0% khi có tốc độ băng).

| Bậc | Cấu hình                                      | Trả lời                           | Dừng nếu                                                                 |
| --- | --------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------ |
| E0  | DEM gốc, head `small`                         | DEM có học được SWEEP-Bench không | Dưới mốc 18,5% của B-spline: sửa nền trước                               |
| E1  | Xuất chunk sạch                               | Tham số hóa                       | –                                                                        |
| E2  | E1 + MSE hành động                            | "Lợi ích của SECD là MSE?"        | –                                                                        |
| E3  | Đường cong, đồng hồ đều + MSE                 | Nén và làm trơn                   | Thua E2 rõ: tăng L                                                       |
| E4  | E3 + đồng hồ trơn theo quan sát (+ căn chỉnh) | H1                                | Không hơn E3 ngoài độ phân tán seed: bài chuyển thành nghiên cứu quy kết |
| E5  | E4 + tiến độ cuối tự do + đầu vào tốc độ      | H2                                | Như H2                                                                   |

Mỗi bậc cần ít nhất 3 seed.

## 7. Rủi ro

- **Đồng hồ có thể không giúp.** Bằng chứng lúc viết (bản review và mục 3.2) nghiêng về MSE. Kết quả âm ở E4 vẫn là một kết quả, nhưng là một bài khác.
- **Chia cho t.** u = (z − x̂) / t khuếch đại sai số khi t nhỏ. Thử nghiệm nhỏ không gặp NaN, nhưng lỗi MeanFlow lớn nhất quan sát được là 50–70.
- **Sai số đồng hồ bị khuếch đại.** Nhiễu 10% trên bước tăng làm sai số tay tăng 3,6 lần (mục 3.1).
- **SOAR và Vela đã chiếm hai phần ba câu chuyện.** Đóng góp phải nằm ở đồng hồ trên task động và ở nghiên cứu quy kết.
- **DEM chưa từng chạy trên SWEEP-Bench** lúc viết.

## Nguồn

- SECD [2609.23305](https://arxiv.org/abs/2609.23305); DEM [2609.18374](https://arxiv.org/abs/2609.18374); MeanFlow (Geng và cộng sự, NeurIPS 2025); Pixel MeanFlow [2601.22158](https://arxiv.org/abs/2601.22158).
- SOAR [2611.30363](https://arxiv.org/abs/2611.30363); Vela [2610.05230](https://arxiv.org/abs/2610.05230); K-MF [2610.00864](https://arxiv.org/abs/2610.00864); RMFP [2609.30127](https://arxiv.org/abs/2609.30127).
- B-spline Policy [2607.09648](https://arxiv.org/abs/2607.09648); Spline Policy [2606.07386](https://arxiv.org/abs/2606.07386); SWEEP-Bench [2611.30637](https://arxiv.org/abs/2611.30637).
- Quy trình lập giả thuyết: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). _Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents_. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065).
