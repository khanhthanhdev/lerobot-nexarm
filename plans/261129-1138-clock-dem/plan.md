# Kế hoạch chi tiết Clock-DEM

Viết ngày 2026-11-29, cập nhật 2026-12-02. Xuất từ các artifact của thread [T-01a226dc](https://ampcode.com/threads/T-01a226dc-df59-76bd-a2b6-1e10f7de7760).

**Trạng thái:** P0, P1, P2 xong. **Vòng A xong cả 8 nhánh** (kết quả ở P3, phân tích ở mục 12). Chưa nhánh nào hơn baseline e0. Vòng B chưa bắt đầu. Code của P1 và thư mục thí nghiệm chưa commit.

Tài liệu trong thư mục này:

| File                                     | Nội dung                                                                                         |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [proposal.md](proposal.md)               | Đề xuất ban đầu và hai kiểm tra CPU trên NexArm                                                  |
| [plan.md](plan.md)                       | Kế hoạch chi tiết, kết quả P0–P3 (file này)                                                      |
| [phase-p5-design.md](phase-p5-design.md) | Thiết kế P5 (đường + tiến độ cuối ρ) và P5′ (đồng hồ sự kiện gripper), cả hai không đạt cổng CPU |
| [architecture.html](architecture.html)   | Sơ đồ kiến trúc DEM + Q(s) + φ và các công thức                                                  |
| [steps.html](steps.html)                 | Minh họa tương tác từng bước (ma trận, đồ thị) trên một chunk thật của sweep6                    |

Liên quan: [review SECD](../reports/secd-review-261129-1038-secd-arxiv-2609-23305.md); thí nghiệm `experiments/261129-dem-clock-sweep6/`; [kế hoạch C, D, E](https://ampcode.com/artifacts/ke-hoach-nghien-cuu-huong-c-d-e-quy-ket-secd-ong-ho-su-kien-7153aea7-c33c-4d92-97a8-58706954246a) (artifact của thread khác; harness SWEEP-Bench dùng lại từ đó).

Tên gọi khác đã đề xuất cho ý tưởng: TEMPO (Time-warped Efficient MeanFlow POlicy), PACE, WarpFlow. Chưa chốt.

## 1. Kết quả cần đạt

1. **Code:** plugin `lerobot_policy_dem` có thêm ba cách tham số hóa đầu ra (chunk sạch, đường cong, đường cong + đồng hồ), bật bằng cờ. Mặc định giữ nguyên hành vi hiện tại, checkpoint cũ nạp được.
2. **Thí nghiệm:** một bậc thang trên 5 task băng chuyền của SWEEP-Bench trả lời ba câu hỏi đặt trước (mục 2).
3. **Quyết định:** viết bài về đồng hồ, hay viết bài quy kết "điều gì trong SECD thật sự có tác dụng", hay dừng (mục 9).

**Thành công** nếu nhánh đồng hồ hơn nhánh đường cong đồng hồ đều ít nhất 5 điểm thành công gộp, cùng dấu trên cả 3 seed huấn luyện. **Kết quả âm có giá trị** nếu chênh lệch đó không có nhưng các bậc trước đo được rõ. **Thất bại** nếu DEM gốc không học được SWEEP-Bench (mục 6, P3).

## 2. Ba câu hỏi đặt trước

| #   | Câu hỏi                                                           | So sánh quyết định                                                 | Thước đo chính                                         |
| --- | ----------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------ |
| Q1  | Xuất chunk sạch và MSE trên hành động có giúp DEM không?          | E0 → E1 → E2                                                       | Thành công trung bình trên băng chạy                   |
| Q2  | Đồng hồ học có thêm gì so với đường cong đồng hồ đều ở cùng loss? | E3 so với E4                                                       | Như trên, cộng sai lệch bước nhả gripper so với expert |
| Q3  | Nếu có, đồng hồ có phụ thuộc quan sát không?                      | E4 so với E4 thay đồng hồ lúc suy luận, và so với đồng hồ toàn cục | Mức giảm thành công khi thay đồng hồ                   |

Thước đo và ngưỡng được cố định ở mục 7, trước khi chạy.

## 3. Những gì đã kiểm tra trước khi cài

**Về phương pháp:**

- **Công thức xuất chunk sạch đúng với hai bài gốc.** Pixel MeanFlow định nghĩa x = z_t − t·u; SOAR dùng u = (z_t − Â)/max(t, 10⁻⁵) cho action chunk (Eq. 6 của SOAR).
- **Trong ablation của chính SOAR, xuất chunk sạch chỉ hơn xuất vận tốc khoảng 1 điểm** (71,9 so với 70,7 trung bình 20 task, độ lệch giữa seed 1–2 điểm). E1 vì vậy là đối chứng bắt buộc, không phải nơi kỳ vọng lợi ích lớn.
- **Loss MeanFlow đi xuyên qua bộ giải mã đường cong–đồng hồ** ổn định trên 3 seed (thử nghiệm nhỏ, mục 3.2 của [proposal.md](proposal.md)).

**Về hạ tầng trên vishc-server-2:**

| Thứ                                 | Trạng thái                                                                                                                                                        |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Worktree                            | `~/code/lerobot-nexarm-clock` (tách từ 45ffac10, các file P1 chép vào bằng scp)                                                                                   |
| Dataset `sweep6`                    | `~/data/sweep6`: 1.200 episode, 103.005 frame, 20 fps, state 8, action 8 (7 khớp + gripper), 2 camera 224², `observation.environment_state` = (\|v\| − 0,25)/0,15 |
| Dataset `sweep20`                   | `~/data/sweep20`: 4.000 episode, 347.916 frame, video                                                                                                             |
| Trọng số DINOv3 ConvNeXt-B, NeoBERT | Đã có trong cache Hugging Face                                                                                                                                    |
| GPU                                 | 8 × A5000, server dùng chung; giới hạn được dùng: 2 GPU, 8 CPU, 48 GB RAM                                                                                         |

## 4. Thiết kế

### 4.1 Các quyết định

1. **Head trả về vận tốc tính từ chunk sạch; objective của gói `dem` không sửa.** Lớp con `CurveClockHead` tính x̂ rồi trả về u = (z − x̂)/max(t, 10⁻³). `MeanFlowObjective.loss` và `.sample` dùng nguyên: mẫu một bước ε − u(ε, 0, 1) chính là x̂. Phương án bị loại: viết lại objective trong plugin, vì phải giữ đồng bộ với gói đang ghim.
2. **Giữ H = 16 token hành động; đường cong lấy từ một phép chiếu cố định.** Lớp xuất của 16 token là đường cong lấy mẫu ở tiến độ đều, Y. Điểm điều khiển C = P·Y, với P = B(s̄)⁺ là ma trận khớp bình phương tối thiểu cố định (L × H). Chunk là x̂ = B(φ)·C. Với đồng hồ đều, B·P là một phép chiếu làm trơn. Lý do: hình dạng head, số tham số và position embedding không đổi. Phương án bị loại: L token đường cong riêng, vì đổi kiến trúc giữa các bậc.
3. **Đồng hồ trơn có K nút.** Một lớp `clock_out` (384 → 1, khởi tạo 0) đọc hidden state của 16 token, pool thành K logit, nội suy tuyến tính thành 15 logit, qua softmax với sàn ε = 10⁻⁴ rồi cộng dồn. K = 15 cho lại đúng đồng hồ của SECD (Eq. 3–4); mặc định K = 5. Lý do: đồng hồ 15 bước tự do làm chunk giật gấp 1,2–1,9 lần demo trong thử nghiệm nhỏ.
4. **Ba chế độ đồng hồ:** `uniform` (không có đồng hồ), `global` (K logit là tham số học, không phụ thuộc quan sát), `conditioned` (từ head).
5. **Loss phụ đặt tại điểm suy luận.** Thêm một lần gọi head tại (ε′, r = 0, t = 1), không JVP:
   - `action_mse_weight` · MSE(x̂, x);
   - `clock_align_weight` · MSE(φ, φ\*), φ\* là đồng hồ của demo (Eq. 7–8 của SECD, W = I, tính cả gripper);
   - `curve_align_weight` · MSE(B_đều·C, Q\*), Q\* là demo nội suy ở tiến độ đều.
6. **Mọi nhánh của bậc thang nhận tốc độ băng.** Cờ `env_state_as_proprio` nối `observation.environment_state` vào vector proprio (8 + 1 chiều), đi vào head qua token proprio và qua AdaLN. Lý do: một frame không cho biết tốc độ băng; và tốc độ băng là đòn bẩy lớn nhất đã đo (7,7% → 29,1% với `planbind`).
7. **Can thiệp lúc suy luận, không huấn luyện lại.** `clock_override` nhận `none`, `uniform` hoặc `demo_mean`. Buffer `demo_clock_mean` lưu trong checkpoint.
8. **Model:** head `small` (27M tham số), cố định theo quyết định của người dùng; ảnh 224 px; batch 32; 60k bước; EMA 0,999; learning rate mặc định của plugin.
9. **Dữ liệu:** sweep6 cho cả bậc thang (rẻ hơn sweep20 khoảng 3 lần, đã có hai mốc `planbind` 18,5% và 33,0%). sweep20 chỉ dùng để xác nhận kết quả cuối.

### 4.2 Cờ cấu hình mới

| Cờ                                                              | Mặc định                  | Giá trị                                                      |
| --------------------------------------------------------------- | ------------------------- | ------------------------------------------------------------ |
| `action_param`                                                  | `velocity`                | `velocity` (bài DEM), `action` (chunk sạch), `curve`         |
| `curve_ctrl_points`                                             | 12 (L = 8 không đạt P0.1) | Số điểm điều khiển cubic, từ 4 đến `chunk_size`              |
| `clock`                                                         | `uniform`                 | `uniform`, `global`, `conditioned`; cần `action_param=curve` |
| `clock_knots`                                                   | 5                         | 2 đến `chunk_size − 1`                                       |
| `clock_override`                                                | `none`                    | `none`, `uniform`, `demo_mean`; chỉ lúc suy luận             |
| `clock_t_floor`                                                 | 1e-3                      | Sàn của t trong u = (z − x̂)/max(t, ·)                        |
| `action_mse_weight`, `clock_align_weight`, `curve_align_weight` | 0                         | Trọng số loss phụ                                            |
| `env_state_as_proprio`                                          | false                     | Nối `observation.environment_state` vào proprio              |

`__post_init__` từ chối các tổ hợp vô nghĩa, ví dụ `clock_align_weight > 0` khi `clock=uniform`.

### 4.3 File thay đổi

Trong `policies/lerobot_policy_dem/` (đã cài, chưa commit):

- **`src/lerobot_policy_dem/curve_clock.py` (mới):** `cubic_basis`, `fit_matrix` (pinv), `clock_from_logits`, `uniform_clock`, `demo_clock`, `demo_curve`, `decode`. Dùng toán tử thường (`where`, `abs`, `relu`) để JVP đi qua được.
- **`head_dem.py`:** `GlobalCondMeanFlowHead.hidden()`; `CurveClockHead(GlobalCondMeanFlowHead)` với `decode(z, r, t, cond)` trả về x̂, `mid`, φ, C, và `forward` trả về u.
- **`configuration_dem.py`:** các cờ ở mục 4.2, kiểm tra hợp lệ, thuộc tính `proprio_dim`.
- **`modeling_dem.py`:** chọn head theo `action_param`; `_endpoint_losses` (loss phụ, log `action_mse`, `clock_kl`, `clock_align`, `curve_align`); `env_state_as_proprio` trong `_states`.
- **Test:** `tests/test_curve_clock.py` (7 test mới), 6 test mới trong `tests/test_dem_policy.py`. 28 test của plugin qua, ở máy này và trên server.
- **`README.md`:** mục "Action parameterization (research)".

Trong `experiments/261129-dem-clock-sweep6/` (chưa commit): `README.md`, `base.yaml`, `run.sh` (train một nhánh, giữ checkpoint 060000, serve và đánh giá 25 ô), `queue.sh` (chạy lần lượt các nhánh trên một GPU, thử lại tối đa 3 lần), `serve_policy.py` (server websocket kiểu openpi cho mọi policy LeRobot, có `TRACE` và `TIMING`), `summarize.sh` (bảng kết quả).

## 5. Bậc thang

Mọi nhánh: DEM, sweep6, tốc độ băng làm đầu vào (trừ E0n), 60k bước, đánh giá checkpoint EMA.

| Nhánh | `action_param` | `clock`            | MSE | Căn chỉnh | Trả lời                                                |
| ----- | -------------- | ------------------ | --- | --------- | ------------------------------------------------------ |
| E0n   | velocity       | –                  | 0   | 0         | Không có tốc độ băng: lặp lại hiệu ứng tốc độ trên DEM |
| E0    | velocity       | –                  | 0   | 0         | Nền                                                    |
| E1    | action         | –                  | 0   | 0         | Q1: tham số hóa                                        |
| E2    | action         | –                  | 1   | 0         | Q1: MSE                                                |
| E3    | curve, L = 12  | uniform            | 1   | 0         | Nén và làm trơn                                        |
| E4a   | curve, L = 12  | conditioned, K = 5 | 1   | 0         | Q2: đồng hồ không neo                                  |
| E4b   | curve, L = 12  | conditioned, K = 5 | 1   | 1         | Q2: đồng hồ có căn chỉnh kiểu SECD                     |
| E4g   | curve, L = 12  | global, K = 5      | 1   | 1         | Q3: đồng hồ toàn cục                                   |

**Hai vòng:**

- **Vòng A (sàng lọc):** 8 lần chạy, một seed (1000), hai hàng đợi trên GPU 5 và 7. Đo được: E0 2,7–2,9 bước/s (≈ 6,1 giờ), các nhánh có loss điểm cuối 2,4–2,6 bước/s (≈ 6,5–7,2 giờ); đánh giá 25 ô ≈ 1,6 giờ.
- **Vòng B (xác nhận):** thêm seed 1001 và 1002. Đề xuất sau vòng A: E0, E3, E4a (6 lần chạy, ≈ 26 giờ trên 2 GPU).

## 6. Các pha

### P0. Kiểm tra trên CPU với dữ liệu SWEEP

| #    | Kiểm tra                                                                                                                                    | Đạt nếu                                                                                                        | Nếu không đạt                                          |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| P0.1 | Độ trung thực trên action của sweep6                                                                                                        | Cubic L = 8 + đồng hồ demo tái tạo chunk với sai số lớn nhất p99 < 0,1 độ lệch chuẩn                           | Tăng L lên 10 hoặc 12                                  |
| P0.2 | Tốc độ băng nằm ở đâu trong demo: tương quan giữa tốc độ băng và (a) quãng đường mỗi chunk, (b) hình dạng đồng hồ demo, (c) hình dạng đường | Ghi lại, không có ngưỡng                                                                                       | Nếu đường đổi mạnh theo tốc độ, P5 bị hủy              |
| P0.3 | Thử nghiệm nhỏ với thiết kế mục 4.1; điều kiện là state + tốc độ băng                                                                       | Không NaN; độ giật của K = 5 dưới 1,2 lần demo; MSE tại điểm suy luận không kém MSE tại điểm ngẫu nhiên quá 5% | Giật: giảm K. MSE kém: quay về MSE tại điểm ngẫu nhiên |

**Kết quả P0:**

- **P0.1 không đạt ở L = 8** (p99 = 0,154), **đạt ở L = 12** (0,099); mặc định đổi thành 12. Đồng hồ chủ yếu quan trọng cho gripper: ở L = 12, đồng hồ đều cho sai số gripper 0,066, đồng hồ demo 0,0001.
- **P0.2:** trong từng họ task, thời lượng episode tương quan −0,71 đến −0,94 với tốc độ; độ dài đường của cả episode gần như không đổi (|r| ≤ 0,3, trừ FruitDrop +0,67); quãng đường mỗi chunk tăng theo tốc độ (r ≈ +0,5); hình dạng đồng hồ demo trong chunk gần như không đổi (r ≤ 0,17, trừ HexSocket 0,39–0,46). **Tốc độ nằm ở việc một chunk đi được bao xa trên đường, không ở hình dạng đồng hồ bên trong chunk.**
- **P0.3** (MLP trên state + tốc độ, 5.000 bước, 3 seed, sai số arm / gripper trên tập giữ lại, độ giật so với demo):

| Nhánh                                 | Arm   | Gripper | Giật |
| ------------------------------------- | ----- | ------- | ---- |
| velocity                              | 0,847 | 1,119   | 73   |
| action                                | 0,466 | 0,852   | 0,26 |
| action + MSE tại điểm cuối            | 0,237 | 0,404   | 0,31 |
| action + MSE tại t ngẫu nhiên         | 0,397 | 0,724   | 0,27 |
| curve đều + MSE                       | 0,237 | 0,404   | 0,30 |
| curve đều + MSE + căn chỉnh đường     | 0,224 | 0,384   | 0,29 |
| curve K = 5 + MSE                     | 0,233 | 0,381   | 1,73 |
| curve K = 5 + MSE + căn chỉnh đồng hồ | 0,233 | 0,391   | 1,25 |
| curve K = 5 + MSE + cả hai căn chỉnh  | 0,219 | 0,366   | 0,63 |
| curve K = 15 + MSE                    | 0,230 | 0,374   | 2,12 |
| curve toàn cục K = 5 + MSE            | 0,237 | 0,404   | 0,30 |

MSE tại điểm cuối hơn rõ MSE tại t ngẫu nhiên, nên giữ quyết định 5. Đồng hồ học thêm 2–6% trên gripper nhưng làm chunk giật hơn; căn chỉnh đường làm phần lớn việc giảm giật. Đồng hồ toàn cục học thành đều (KL 0,001). (Vòng A sau đó cho thấy dự đoán "căn chỉnh giúp" của P0.3 sai trong vòng kín: mục 12.)

### P1. Cài đặt trong plugin

Test, mỗi cái nhắm vào một lỗi cụ thể:

- **Mặc định không đổi:** `action_param=velocity` có cùng khóa `state_dict` và cùng đầu ra như trước với cùng seed.
- **Đại số chunk sạch:** mẫu một bước bằng đúng `decode(ε, 0, 1)`.
- **Phép chiếu:** B_đều·P là lũy đẳng.
- **Đồng hồ:** φ₀ = 0, φ cuối = 1, tăng ngặt kể cả với logit ±50; K = 15 khớp công thức Eq. 3–4 tính trực tiếp.
- **Đồng hồ demo:** chunk (0,0), (3,0), (3,1) cho φ₁\* = 0,75 (tính tay).
- **Khởi tạo:** `curve` + `conditioned` cho cùng đầu ra với `curve` + `uniform` ở bước 0.
- **JVP:** `torch.func.jvp` theo t khớp sai phân hữu hạn.
- **Gradient:** loss tới tham số đồng hồ khi `conditioned`; với `global`, hai quan sát khác nhau cho cùng φ.
- **Loss phụ:** trọng số 0 cho đúng loss của objective.
- **`clock_override=uniform`:** đổi chunk khi và chỉ khi đồng hồ không đều.
- **Tốc độ băng:** đổi `observation.environment_state` thì chunk đổi; nhận cả dạng (B,) và (B, 1).
- **Lưu/nạp:** giữ được `demo_clock_mean`.

Đã xong: `uv run pytest policies/lerobot_policy_dem` và pre-commit trên các file đã sửa đều qua.

### P2. Harness trên server

**Kết quả:** 200 bước E4b chạy được (14,2 GB GPU, 116M tham số học, 338M tổng); một ô FruitDrop 0,20 chạy hết 20 episode. RAM: mỗi lần huấn luyện ≈ 11 GB, server + mô phỏng lúc đánh giá ≈ 7,5 GB, nên hai lần chạy song song nằm trong 48 GB. `serve_policy.py` chạy qua `uv run --with msgpack --with websockets` vì venv LeRobot không có hai gói này.

Lỗi harness gặp và đã sửa trong vòng A:

- `run.sh` không truyền `--speed-token`: lần đánh giá đầu của e0 bị server từ chối, phải chạy lại.
- `$?` trong dòng `echo "$(date -u) ... $?"` là mã thoát của `date`, nên status ghi sai "exit 0"; đã sửa thành `rc=$?`.
- `serve_policy.py` coi mọi checkpoint là có điều kiện tốc độ vì dataset luôn có cột tốc độ; e0n không đánh giá được cho tới khi `USES_SPEED` kiểm tra thêm `env_state_as_proprio`.
- e4b chết hai lần (bước 2.350 và khoảng 2.700) vì một tín hiệu bên ngoài không rõ nguồn, không phải OOM; chạy lại từ đầu thì xong.

### P3. Vòng A

Giao thức đánh giá giống các lần chạy `planbind`: 5 task (AppleGrasp, DivertPick, FruitDrop, HexSocket, NamedPick) × 0,10 / 0,20 / 0,30 / 0,40 m/s và băng dừng × 20 episode, seed 1000, cùng bộ nền, `exec=sync`.

| Kiểm tra sau vòng A                                | Hành động                                    | Kết quả                           |
| -------------------------------------------------- | -------------------------------------------- | --------------------------------- |
| E0 dưới 23%                                        | Tối đa 2 lần chạy sửa nền, vẫn dưới thì dừng | E0 = 63,0%, đạt                   |
| E0n không thấp hơn E0                              | Tốc độ băng chưa tới head: sửa trước         | E0n = 24,3%, tốc độ tới được head |
| Lỗi MeanFlow của nhánh chunk sạch vượt 100 kéo dài | Nâng sàn của t lên 0,05                      | Không xảy ra                      |

**Kết quả vòng A (một seed, chỉ để sàng lọc).** Mỗi cột tốc độ là số episode thành công trên 100 (5 task × 20); "Chạy" là 4 tốc độ (400), "Bỏ FD" là không tính FruitDrop (320).

| Nhánh                                                  | 0,10 | 0,20 | 0,30 | 0,40 | Chạy            | Bỏ FD           | Băng dừng |
| ------------------------------------------------------ | ---- | ---- | ---- | ---- | --------------- | --------------- | --------- |
| e0 (velocity)                                          | 63   | 64   | 64   | 61   | **252 (63,0%)** | **173 (54,1%)** | 0/100     |
| e4a (curve + đồng hồ K = 5 + MSE, không căn chỉnh)     | 60   | 62   | 60   | 61   | 243 (60,8%)     | 163 (50,9%)     | 4/100     |
| e2 (action + MSE)                                      | 62   | 60   | 62   | 53   | 237 (59,3%)     | 157 (49,1%)     | 2/100     |
| e1 (action, không MSE)                                 | 61   | 56   | 53   | 53   | 223 (55,8%)     | 144 (45,0%)     | 0/100     |
| e3 (curve đều + MSE)                                   | 61   | 51   | 52   | 52   | 216 (54,0%)     | 137 (42,8%)     | 1/100     |
| e4b (curve + đồng hồ K = 5 + MSE + căn chỉnh)          | 63   | 57   | 49   | 43   | 212 (53,0%)     | 132 (41,3%)     | 1/100     |
| e4g (curve + đồng hồ toàn cục K = 5 + MSE + căn chỉnh) | 56   | 52   | 36   | 44   | 188 (47,0%)     | 108 (33,8%)     | 0/100     |
| e0n (như e0, không có tốc độ băng)                     | 13   | 37   | 30   | 17   | 97 (24,3%)      | 45 (14,1%)      | 4/100     |

Theo task (tổng 4 tốc độ chạy, trên 80):

| Task       | e0  | e1  | e2  | e3  | e4a | e4b | e4g | e0n |
| ---------- | --- | --- | --- | --- | --- | --- | --- | --- |
| AppleGrasp | 39  | 28  | 37  | 27  | 38  | 31  | 34  | 6   |
| DivertPick | 70  | 77  | 73  | 69  | 76  | 53  | 35  | 21  |
| FruitDrop  | 79  | 79  | 80  | 79  | 80  | 80  | 80  | 52  |
| HexSocket  | 22  | 8   | 10  | 7   | 8   | 16  | 5   | 0   |
| NamedPick  | 42  | 31  | 37  | 34  | 41  | 32  | 34  | 18  |

**Tổng hợp vòng A (một seed):**

- **Tốc độ băng:** e0n 24,3% so với e0 63,0%. Đầu vào tốc độ là đòn bẩy lớn nhất; e0n tốt nhất ở 0,20 m/s, gần tốc độ trung bình của dữ liệu.
- **Q1:** E0 63,0 → E1 55,8 → E2 59,3. Chunk sạch mất khoảng 7 điểm; MSE tại điểm cuối lấy lại khoảng một nửa.
- **Q2:** E3 54,0 → E4a 60,8 (+6,8, khoảng 2 sai số chuẩn); E4b 53,0. Căn chỉnh kiểu SECD có hại, nhất là ở tốc độ cao (DivertPick: e4a 76, e4b 53, e4g 35 trên 80).
- **Q3:** cùng loss có căn chỉnh, đồng hồ theo quan sát (e4b 53,0) hơn đồng hồ toàn cục (e4g 47,0) 6 điểm. Chưa chạy `clock_override`.
- **Băng dừng:** mọi nhánh 0–4/100, kể cả e0n không có token tốc độ, nên nguyên nhân chính nhiều khả năng là sweep6 không có demo băng dừng, không chỉ do token ngoài phân bố.
- **HexSocket:** mọi nhánh xuất chunk sạch mất nhiều nhất ở đây (5–16 so với 22 của e0).
- **Chưa nhánh nào hơn e0.**

### P4. Vòng B và can thiệp

1. Thêm 2 seed (1001, 1002) cho E0, E3, E4a.
2. Đánh giá lại E4a với `clock_override=uniform` và `demo_mean` (không train lại, ≈ 1,6 giờ mỗi lần).
3. Ghi trace gripper và xem video thất bại HexSocket của E0 so với E3.
4. Bỏ loss căn chỉnh khỏi mọi nhánh sau này.
5. Xác nhận trên sweep20 chỉ khi kết quả sweep6 dương.

### P5. Tiến độ cuối tự do (đã bỏ)

Không đạt kiểm tra CPU: hình học của đường phụ thuộc tốc độ. P5′ (đồng hồ sự kiện gripper) cũng không đạt cổng CPU và chưa được kích hoạt. Chi tiết: [phase-p5-design.md](phase-p5-design.md).

### P6. Ghi kết quả

README của thí nghiệm theo mẫu của repo (giả thuyết, dữ liệu, lệnh, checkpoint, kết quả), cập nhật `experiments/README.md`, và quyết định ở mục 9.

## 7. Thước đo và quy tắc quyết định

**Thước đo chính:** tỉ lệ thành công trung bình trên 4 tốc độ băng chạy, 5 task (400 episode mỗi checkpoint).

**Thước đo phụ:** thành công bỏ FruitDrop và theo từng tốc độ; trên FruitDrop, số episode không nhả gripper và sai lệch bước nhả so với expert (74 / 52 / 42 / 38 bước ở bốn tốc độ); độ giật của hành động đã thực thi; thời gian suy luận p50 và p95; băng dừng.

**Quy tắc:**

- **Một hiệu ứng được coi là có** khi chênh lệch gộp trên 3 seed (1.200 episode mỗi nhánh) đạt ít nhất 5 điểm và cùng dấu ở cả 3 seed.
- **Kiểm định:** McNemar ghép cặp theo episode trong từng seed, khoảng Wilson cho từng nhánh.
- **Vòng A chỉ để sàng lọc.** Không kết luận từ một seed.
- **Q3 dương** khi thay đồng hồ bằng `demo_mean` làm mất ít nhất một nửa lợi ích của E4 so với E3, và E4g kém E4 theo ngưỡng trên.

## 8. Rủi ro

| Rủi ro                                         | Dấu hiệu                                        | Xử lý                                                         |
| ---------------------------------------------- | ----------------------------------------------- | ------------------------------------------------------------- |
| Đồng hồ không có đất trên benchmark này        | E4 ≈ E3; e0 gần phẳng theo tốc độ (61–64%)      | Chấp nhận kết quả âm; bài chuyển hướng (mục 9)                |
| Chia cho t làm loss bất ổn                     | Lỗi MeanFlow tăng vọt                           | Nâng sàn của t; giảm learning rate head                       |
| Loss tại điểm suy luận kéo mẫu về trung bình   | Thành công giảm dù loss train thấp              | Báo cáo độ phân tán; thử trọng số 0,3                         |
| Đĩa: mỗi checkpoint DEM 1,6 GB vì chứa NeoBERT | –                                               | Chỉ lưu checkpoint cuối                                       |
| Server dùng chung                              | Tiến trình bị dừng từ bên ngoài, SSH tunnel sập | `queue.sh` thử lại và chạy tiếp từ `checkpoints/last`         |
| SOAR và Vela đã chiếm phần lớn câu chuyện      | –                                               | Đóng góp phải là đồng hồ trên task động và nghiên cứu quy kết |

## 9. Quyết định sau P4

| Kết quả                  | Hướng đi                                                                                                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| E4 hơn E3, và Q3 dương   | Bài về đồng hồ: thêm RoboMimic Transport để so trực tiếp với Bảng III của SECD                                   |
| E4 hơn E3, Q3 âm         | Một lịch thời gian trung bình là đủ: bài hẹp hơn về đồng hồ toàn cục                                             |
| E4 ≈ E3, nhưng E2 hơn E0 | Bài quy kết: lợi ích kiểu SECD đến từ MSE và tham số hóa, không từ đồng hồ                                       |
| Không nhánh nào hơn E0   | Dừng hoặc chuyển sang task mà thời điểm hành động phụ thuộc tốc độ nhiều hơn; ghi kết quả vào thư mục thí nghiệm |

Sau vòng A, kết quả đang nghiêng về dòng cuối.

## 10. Lịch

| Pha | Việc                        | Thời gian                                 | Trạng thái        |
| --- | --------------------------- | ----------------------------------------- | ----------------- |
| P0  | Ba kiểm tra CPU trên sweep6 | 0,5–1 ngày                                | Xong              |
| P1  | Cài đặt và test             | 1,5 ngày                                  | Xong, chưa commit |
| P2  | Harness, chạy thử           | 0,5 ngày                                  | Xong              |
| P3  | Vòng A                      | ≈ 2 ngày chạy máy (2 GPU)                 | Xong              |
| P4  | Vòng B, can thiệp, trace    | ≈ 26 giờ chạy máy + 1,6 giờ mỗi can thiệp | Chưa bắt đầu      |
| P6  | Ghi kết quả, quyết định     | 0,5 ngày                                  | –                 |

## 11. Đã quyết

1. **Cỡ head:** `small` (27M).
2. **Dữ liệu:** sweep6 trước.
3. **Tài nguyên:** tối đa 2 GPU, 8 CPU, 48 GB RAM trên vishc-server-2.
4. **P5:** bỏ. **P5′:** không cài cho tới khi có bằng chứng thời điểm gripper gây thất bại.

## 12. Phân tích sau vòng A

### 12.1 Loss khi train không giải thích được kết quả

Trung bình 50 dòng log cuối (mỗi dòng là một batch 32 mẫu):

| Nhánh | meanflow_mse | grad norm | clock_kl | Băng chạy |
| ----- | ------------ | --------- | -------- | --------- |
| e3    | **0,012**    | 0,53      | 0        | 54,0      |
| e2    | 0,014        | 0,66      | –        | 59,3      |
| e4g   | 0,018        | 0,68      | 0,009    | 47,0      |
| e4a   | 0,022        | 0,63      | 0,010    | 60,8      |
| e0    | 0,027        | 0,42      | –        | **63,0**  |
| e4b   | 0,034        | **0,91**  | 0,212    | 53,0      |
| e1    | **0,079**    | 0,51      | –        | 55,8      |

`action_mse` của các nhánh có MSE là 0,002–0,007. Đồng hồ demo có KL tới đồng hồ đều khoảng 0,26.

- **Xếp hạng loss không khớp xếp hạng thành công.** e3 fit tốt nhất nhưng đứng gần cuối; e0 fit trung bình nhưng đứng đầu. Chênh lệch nằm ở tổng quát hóa và vòng kín, không ở khả năng fit dữ liệu train. Giả thuyết "chia cho t làm tối ưu bất ổn" yếu đi: không có dấu hiệu bùng nổ loss hay grad norm.
- **Đồng hồ của e4a gần như đều** (KL 0,010). Phần e4a hơn e3 vì vậy nhiều khả năng không phải nhờ hình dạng đồng hồ: có thể là nhiễu một seed hoặc ảnh hưởng của lớp `clock_out` lên việc huấn luyện. Cần `clock_override=uniform` và thêm seed để phân biệt.
- **Căn chỉnh làm đúng việc của nó nhưng có hại.** e4b kéo đồng hồ rất sát demo (KL 0,212, `clock_align` 0,003), grad norm cao nhất, và tụt mạnh ở tốc độ cao. Đồng hồ demo theo độ dài cung là một mục tiêu sai cho thực thi vòng kín.
- `max meanflow_mse` (4,275–4,279 ở mọi nhánh chunk sạch, 2,02 ở e0) là loss của bước đầu tiên, không đo được spike giữa quá trình train.

### 12.2 Vì sao thêm Q và φ không giúp (giả thuyết, chưa kiểm chứng)

| Bước     | Thay đổi                       | Băng chạy   | Chênh lệch |
| -------- | ------------------------------ | ----------- | ---------- |
| e0 → e1  | Xuất vận tốc → xuất chunk sạch | 63,0 → 55,8 | −7,2       |
| e1 → e2  | Thêm MSE tại điểm cuối         | 55,8 → 59,3 | +3,5       |
| e2 → e3  | Thêm Q(s) với đồng hồ đều      | 59,3 → 54,0 | −5,3       |
| e3 → e4a | Thêm φ học được                | 54,0 → 60,8 | +6,8       |

- Phần lớn điểm mất xảy ra ở bước đổi sang chunk sạch, trước khi có Q.
- Q với đồng hồ đều là một bộ lọc làm trơn (12 điểm điều khiển cubic); bước gripper 1 frame bị nhòe và các góc gắt bị làm tròn.
- Trên một chunk minh họa (FruitDrop, episode 580, frame 20; xem [steps.html](steps.html)), RMS sai số chunk khi giải mã cùng đường cong C bằng các đồng hồ khác nhau là: đều 0,197 (gripper 0,454); 5 nút khớp sát φ\* 0,239 (0,412); 5 nút khớp x̂ tốt nhất 0,102 (0,268); φ\* của demo 0,012 (0,022). Ép đồng hồ về φ\* làm chunk tệ hơn cả đồng hồ đều vì một đồng hồ dùng chung cho cả 8 chiều; nhưng một đồng hồ 5 nút khớp đúng mục tiêu vẫn giảm được một nửa sai số. Đây là một chunk, chưa phải thống kê trên toàn dataset.

### 12.3 Điểm yếu hiện tại

1. Chưa nhánh nào hơn baseline e0; kết quả dương duy nhất là tương đối (e4a so với e3).
2. Chỉ một seed; độ phân tán giữa seed train chưa biết.
3. Benchmark gần như không cần đồng hồ: e0 phẳng theo tốc độ, FruitDrop bão hòa.
4. Thí nghiệm CPU dự đoán sai hướng của căn chỉnh; các MLP không thấy ảnh.
5. Nguyên nhân chunk sạch mất 7 điểm chưa được chẩn đoán.
6. So sánh ở cùng số bước, không cùng chi phí tính toán (loss điểm cuối tốn thêm khoảng 20% mỗi bước).
7. Băng dừng 0–4/100 ở mọi nhánh.
8. Đánh giá `exec=sync` bỏ qua thời gian suy luận, nên ưu điểm 7 ms/lần gọi của DEM không ảnh hưởng tới điểm.
9. Tính mới hẹp: SOAR đã làm x-prediction với MeanFlow; đồng hồ lấy từ SECD.

### 12.4 Việc tiếp theo, theo thứ tự rẻ nhất

1. Đánh giá E4a với `clock_override=uniform`. Dự đoán: gần như không đổi (≈ 60%), vì đồng hồ đã gần đều.
2. Thêm 2 seed cho E0, E3, E4a.
3. Xem video thất bại HexSocket của E0 so với E3: sai vị trí hay sai thời điểm gripper.
4. Tính bảng độ trung thực theo đồng hồ (đều / khớp φ\* / khớp x̂ / φ\*) trên toàn sweep6.

## Nguồn

- SECD [2609.23305](https://arxiv.org/abs/2609.23305); DEM [2609.18374](https://arxiv.org/abs/2609.18374); Pixel MeanFlow [2601.22158](https://arxiv.org/abs/2601.22158); SOAR [2611.30363](https://arxiv.org/abs/2611.30363); SWEEP-Bench [2611.30637](https://arxiv.org/abs/2611.30637).
- Thí nghiệm trong repo: `experiments/261119-dem-history-ablation-libero` (công thức huấn luyện DEM), `experiments/261129-dem-clock-sweep6` (bậc thang này).
- Script và log của các kiểm tra CPU: `.amp/in/clockdem/` (không commit).
