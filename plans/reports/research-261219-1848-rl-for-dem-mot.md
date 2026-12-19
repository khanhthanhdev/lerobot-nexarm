# RL cho DEM + MoT: các bài mới nhất và hướng thử nghiệm

Ngày: 2026-12-19. Nguồn: alphaXiv `discover_papers` (9 truy vấn, khoảng 100 kết quả, phần lớn từ 08–12/2026) và Exa; 16 bài được đọc toàn văn bằng `answer_pdf_queries`. Số liệu là do các bài tự báo cáo, chưa kiểm chứng độc lập.

## Kết luận

DEM sinh chunk 16 × 6 bằng **một lần forward MeanFlow** từ noise, nên ánh xạ noise → action là tất định khi đã biết observation. Ba nhóm phương pháp RL năm 2026 tận dụng được đúng điểm này. Thứ tự nên thử, từ rẻ đến đắt:

1. **Offline, không cần thêm tương tác.** Dùng advantage-weighted MeanFlow loss (theo công thức của bài "Dissecting") trên demo, rollout thật và intervention. Song song có thể thử **AWLS**: một noise shaper khoảng 1M tham số trên DEM-MoT đóng băng.
2. **Online trong sim** (`NexArmStackBowls`, đã có reward dense và cờ stage): steer noise kiểu DSRL/RTN, hoặc **SFG**, tức Q-gradient trực tiếp qua decode một bước, chỉ cập nhật một block muộn của action expert.
3. **Online trên tay thật** khoảng 50 episode theo kiểu **SRS**. SRS đã nâng tác vụ xếp 3 cốc theo thứ tự trên SO-101 từ 30.7% lên 78.7%.

**Điều kiện tiên quyết:** policy gốc phải đã thành công một phần. SFG không cứu được policy gốc ở 5% (task Transport đứng ở 0), và AWLS cảnh báo rằng một decoder BC "quá sắc" thì không còn phản ứng với noise. Hiện tại DEM single-order đạt 5/20 trong sim, còn hai run MoT (real, sweep80) chưa có kết quả. Vì vậy cần chốt base trước.

## Trên SWEEP-Bench nên làm best-of-N với critic học offline trước

Phần này xếp hạng các phương pháp theo độ dễ, tốc độ và hiệu quả khi áp dụng cho DEM `e0` trên SWEEP-Bench (sim ManiSkill song song, reward success thưa, base 61.8%). Nguồn là 9 bài đọc thêm ngày 2026-12-19, cộng với các bài ở những phần dưới. **Ghi chú về `e0`:** chunk của `e0` thay đổi rất ít theo noise (khoảng 10–17% quãng di chuyển của chunk, quyết định gripper chỉ đổi ở 0.5% số bước). Vì vậy các cách chỉ đổi noise có rất ít quyền điều khiển, và best-of-N chọn giữa các noise thông thường cũng gần như chọn giữa những chunk giống nhau. Muốn best-of-N có tác dụng, phải tạo ứng viên đa dạng hơn: nhân noise lên 2–3σ, và thêm các offset action nhỏ (0.05 rad) hoặc các anchor chuyển động kiểu AnchorQ. Trước khi làm, cần đo khoảng cách giữa các ứng viên trong sim.

| # | Cách | Loại | Học gì | Công sức trên DEM | Kết quả trong bài |
| --- | --- | --- | --- | --- | --- |
| 1 | **Best-of-N với critic** ([GAF](https://www.alphaxiv.org/abs/2607.02092), [VERITAS](https://www.alphaxiv.org/abs/2606.18247), [QGF](https://www.alphaxiv.org/abs/2606.11087)) | Offline, steering lúc inference | Một critic nhỏ Q(obs, chunk), train bằng IQL trên rollout của chính DEM | 1–2 ngày | GAF: robot thật 60.0 → 82.5% với critic 2.7M tham số học từ 40 rollout/task. VERITAS: +12.6% trong sim (SIMPLER) với N = 5, bão hoà sau N = 8. QGF + best-of-4 ngang best-of-16 |
| 2 | **Fine-tune trên rollout thành công** (VERITAS bước 2, [LoopEngine](https://www.alphaxiv.org/abs/2612.06147), [Dissecting](https://www.alphaxiv.org/abs/2609.28161) với trọng số AWR) | Offline, sửa trọng số head | Head DEM, dùng loss MeanFlow có lọc hoặc có trọng số | 1 ngày | VERITAS: thêm +9.7% (Stack Blocks 31.3 → 59.2%). LoopEngine: RoboTwin 83.65 → 89.34, Franka 48.2 → 72.0 ([code](https://github.com/BofangJia/LoopEngine)) |
| 3 | **Residual + chọn bằng Q** ([SRS](https://www.alphaxiv.org/abs/2612.28005), [SFEdit](https://www.alphaxiv.org/abs/2612.29330)) | Online, DEM đóng băng | Actor residual hoặc bước sửa action theo gradient critic | Chế độ residual đã có trong `rl_sweep.py`; bước chọn mất thêm khoảng 1 ngày | SRS: LIBERO 33.6 → 80.6%. SFEdit: OGBench 87.6% so với DSRL 62.1%, robot thật 28.9 → 84.4% sau 45 phút ([code](https://github.com/wkguo/SFEdit_sim)) |
| 4 | **AnchorQ** ([2610.22852](https://www.alphaxiv.org/abs/2610.22852)) | Online, steering noise quanh các anchor | Critic ensemble cho particle sinh quanh 7 anchor chuyển động | 2–4 ngày. Phải đảo ngược a = G(z) cho DEM một bước | LIBERO-15T 8.5 → 86.0% sau 250k step, so với DSRL 48.3% |
| 5 | **SFG** ([2611.37096](https://arxiv.org/abs/2611.37096)) | Online, fine-tune head bằng Q-gradient | Head, với giới hạn bước theo hành vi (functional step) | 2–3 ngày ([code](https://github.com/hxzanyh/sfg)) | Robomimic/Kitchen 0.43 → 0.98. MeanFlow một bước là thiết lập chính của bài |

Các cách bị loại vì không hợp với DEM một bước hoặc với SWEEP:

- **QPILOTS và gradient guidance mỗi bước (QGF, GAF):** guidance chạy trên các bước Euler trung gian. QPILOTS hoàn toàn không steer ở t = 0. Với DEM thì phải sample 2–4 bước MeanFlow, hoặc lấy gradient theo z.
- **Residual Velocity Steering:** dùng demo chứ không dùng reward, và khi chỉ có một bước thì kém hơn (49.3 so với 52.4%).
- **Freeze, Don't Clone:** chủ yếu là một nguyên tắc: khi train online thì đừng giữ loss BC trên dữ liệu online.
- **Bộ chấm bằng VLM của VERITAS:** chính tác giả ghi rằng nó yếu với cảnh chuyển động nhanh, mà băng chuyền đúng là trường hợp đó.

Thứ tự làm trên SWEEP:

1. Chạy `e0` với ngẫu nhiên đầy đủ, khoảng 200 episode mỗi task thử nghiệm, trong sim song song. Bước này cho luôn tỉ lệ base và dữ liệu có nhãn success.
2. Train critic IQL trên chunk (γ = 0.97 cho mỗi quyết định, expectile 0.7, như GAF).
3. Eval best-of-16 trên các ứng viên đa dạng (noise đã nhân thêm và offset action). Vì DEM chỉ cần một bước, 16 chunk chỉ tốn một batch forward. Lúc thu rollout ở bước 1 cũng phải sample cùng kiểu ứng viên này, để critic đã thấy chúng.
4. Fine-tune head DEM trên các rollout thành công của best-of-N (lặp lại như VERITAS hoặc LoopEngine).
5. Chỉ khi 1–4 không đủ mới chuyển sang online: `rl_sweep.py --mode residual` cộng thêm bước chọn bằng Q.

## MoT giúp gì cho RL

Trong `mot.py`, context expert chỉ attend vào context và **không phụ thuộc vào noisy chunk hay `(r, t)`**. Khi đóng băng DINOv3, NeoBERT và context expert trong lúc RL:

- `ctx_kv` của mỗi observation có thể được tính một lần rồi cache trong replay buffer. Khi đó actor update và các lần sample K candidate (RTN dùng K = 64, Advantage Guidance dùng K ≈ 7) chỉ chạy qua action expert, mỗi lần head pass mất khoảng 15 ms.
- Bài "RL for VLAs requires updating only a single layer" cho thấy chỉ cần train **block 14/18 của action expert** trong π0.5 là đạt mức full fine-tune (thật: 53.33% → 100% trên Franka). Với head `new100m` (8 block), vị trí tương đương là block 5–7. Bài đó không thử train phần backbone tương ứng với context expert, và kết quả nhạy hơn khi chọn layer ở backbone, nên giữ context expert đóng băng.
- Critic có thể đọc cùng `ctx_kv` (hoặc pooled context) thay vì tự chạy một vision encoder riêng.

## Nhóm 1: offline / advantage (không cần tương tác mới)

| Bài                                                                                                                      | Ý chính                                                                                                                                                                                 | Kết quả                                                                                                                    | Áp dụng cho DEM                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [Dissecting Advantage-Guided Post-Training](https://www.alphaxiv.org/abs/2609.28161) (SJTU/Xiaomi)                       | IQL τ = 0.8, **n-step TD advantage** (γ = 0.96/chunk, n = 10), chuẩn hoá trong 8 bin của V và riêng theo từng nguồn dữ liệu, trọng số AWR `exp(clip(z, −2, 2))` trên loss flow-matching | Robot thật, 4 task: SFT 0.11 → **0.74**; lọc dữ liệu chỉ đạt 0.50, DAgger 0.45. Q − V gần như ngẫu nhiên trên dữ liệu thật | Chỉ đổi trọng số loss, không đổi kiến trúc. Cài trên LeRobot. **Nên làm đầu tiên**                                     |
| [Evo-RL](https://www.alphaxiv.org/abs/2610.13345) ([code](https://github.com/MINT-SJTU/Evo-RL))                          | Value model chỉ dùng ảnh; chọn 10% segment có advantage cao nhất rồi up-sample; BC trên các frame người điều khiển trong intervention                                                   | SO-101 folding 55.56 → 76.67; fine-tune mất 4 h 52 phút, so với ước tính 64 h của RECAP                                    | Gần nhất với setup leader-arm intervention của NexArm                                                                  |
| [AWLS](https://www.alphaxiv.org/abs/2610.27736) (CoRL 2026)                                                              | Noise shaper `T(o,ε) = ε + Δ(o,ε)` khoảng 1M tham số, decoder một bước đóng băng; loss tái tạo có trọng số `exp(3·Ã)` theo IQL                                                          | MeanFlow sim 58.4 → 65.4; UR5e thật 45/100 → **65/100** chỉ từ 70 demo/task; trên robot thật vượt cả DSRL (50) và FQL (51) | Khớp trực tiếp với giao diện `_initial_noise` của DEM (z có 96 chiều)                                                  |
| [π\*0.6 RECAP](https://www.alphaxiv.org/abs/2511.14759)                                                                  | Value phân phối (201 bin) dự đoán số bước còn lại tới success; token "Advantage: positive" có dropout                                                                                   | Throughput tăng hơn 2 lần trên laundry và espresso                                                                         | Xem cảnh báo bên dưới                                                                                                  |
| [Advantage Guidance](https://www.alphaxiv.org/abs/2610.19783) ([code](https://github.com/zhouzypaul/advantage-guidance)) | Residual flow trên BC đóng băng + "action imagination" + guidance tương phản                                                                                                            | Chỉ có sim (OGBench)                                                                                                       | **Cảnh báo:** đưa advantage scalar thô vào AdaLN thì bị bỏ qua (cosine gradient ≈ 1 giữa nhãn thật và nhãn ngẫu nhiên) |
| [OVOGO](https://www.alphaxiv.org/abs/2611.30477)                                                                         | Critic xếp hạng đóng băng, cập nhật kiểu GRPO trên candidate mới sample tại observation trong replay                                                                                    | UR5e xếp khối 45% → **80%** từ 100 rollout offline; RECAP đạt 65%                                                          | Critic dùng lại được; tỉ số likelihood SDE cần suy lại cho MeanFlow một bước                                           |

Cảnh báo của Advantage Guidance trùng với lỗi DEM đã gặp: head bỏ qua instruction (thay đổi 0.3 so với 25 giữa các lần draw noise, xem README plugin). Vì vậy **nên dùng trọng số AWR thay vì token advantage**. Nếu vẫn dùng token, phải kiểm tra chunk có đổi theo nhãn advantage hay không.

## Nhóm 2: online, chỉ steer noise hoặc residual (DEM đóng băng)

| Bài                                                                                | Ý chính                                                                                                      | Kết quả                                                                                                                                |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| [Steer, Refine, and Select (SRS)](https://www.alphaxiv.org/abs/2612.28005) (KAIST) | SAC trên noise kiểu DSRL, thêm residual action có neo, chọn candidate có Q cao hơn                           | **SO-101 Stack Cups (3 cốc theo thứ tự, 50 episode thật): 30.7% → 78.7%**, DSRL 44.0%. LIBERO 33.6% → 80.6%                            |
| [Reward-Tilted Noise](https://www.alphaxiv.org/abs/2612.03730) (MIT/UvA)           | Actor noise Gaussian + IQL trên action, REINFORCE trên K = 64 candidate, KL tới N(0, I)                      | MetaWorld 55.3% → 67.6% sau 50k step/task; triển khai bằng mean, không sample σ đầy đủ                                                 |
| [LoRN](https://www.alphaxiv.org/abs/2611.23628) (NVIDIA)                           | Giữ noise trên "vỏ" Gaussian bằng `z = √(1−s²)ε + s√N·d`                                                     | Steer train trong sim, chạy trên tay thật: cube to bowl 0/10 → 6/10. Steer cộng thẳng vào noise (không giữ chuẩn) **thua base policy** |
| [CANDO](https://www.alphaxiv.org/abs/2611.04543)                                   | Hướng residual trên noise, học bằng backprop critic qua generator đóng băng, cộng gate và ensemble 10 critic | Sim 57.8% → 91.4%; robot thật hai tay 40% → 87.5%                                                                                      |

Với DEM một bước, 64 lần decode chỉ là một batch của action expert. Kết hợp với `ctx_kv` đã cache, chi phí steer gần như không đáng kể.

## Nhóm 3: online, fine-tune trọng số bằng Q-gradient

| Bài                                                                                                     | Ý chính                                                                                                                                                                                               | Kết quả                                                                                                                         |
| ------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [Simple Flow Gradient (SFG)](https://arxiv.org/abs/2611.37096) ([code](https://github.com/hxzanyh/sfg)) | Q-gradient trực tiếp qua `a = ε − u(ε, 0, 1 \| s)`. Không có anchor; mỗi episode chiếu update sao cho RMS thay đổi của chunk trên 32 state × 8 noise mẫu ≤ δ = 0.01. Encoder đóng băng, actor lr 3e-7 | 7 task Robomimic/Kitchen: 0.43 → **0.98**. **One-step MeanFlow là thiết lập chính.** Transport bắt đầu từ 5% thì không học được |
| [QF3](https://www.alphaxiv.org/abs/2610.08789) (Berkeley)                                               | Q-gradient lên dự đoán Euler một bước từ action trong replay, clip theo từng toạ độ, anchor `‖v − v_base‖²`, LoRA rank 4 trên action head của VLA                                                     | ABC-Sim 91% → 95%, nhanh hơn 22%                                                                                                |
| [Single layer](https://www.alphaxiv.org/abs/2611.37735)                                                 | Xem phần MoT                                                                                                                                                                                          | Franka thật 53.33% → 100%                                                                                                       |

iMFPO và Score-Based One-step MeanFlow (MeanFlow + PPO/SAC) chỉ train từ đầu trên locomotion với 4096 env song song, nên không hợp với NexArm.

## Đề xuất thử nghiệm

| #   | Thí nghiệm                                                                                                                                    | Cần                                                | Đo                                                                                                                   |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 0   | Chốt base: kết quả `261216-dem-mot-*`; đo **độ nhạy noise** của checkpoint (thay đổi của chunk giữa các lần draw z, so với khi đổi state)     | GPU, tay thật                                      | Nếu chunk gần như không đổi theo z thì bỏ qua nhóm 2                                                                 |
| 1   | **AWR-DEM-MoT offline**: IQL + n-step TD trên `ctx` đã cache, trọng số AWR trên `meanflow_mse`                                                | ~100 rollout thật + intervention của 261117/261216 | Success 10 episode thật so với base; chẩn đoán offline (advantage của cửa sổ takeover > cửa sổ policy ngay trước đó) |
| 2   | **Noise steering trong sim**: actor SAC/RTN trên z, giữ chuẩn kiểu LoRN, DEM-MoT đóng băng, reward dense hoặc stage của `NexArmStackBowls-v0` | GPU, MuJoCo EGL                                    | `pc_success` và `pc_<stage>` qua `lerobot-nexarm-eval`; thử sim → real như LoRN                                      |
| 3   | **SFG trên block 5–7 của action expert**, có giới hạn functional step                                                                         | Như #2                                             | So với #2 ở cùng số env step                                                                                         |
| 4   | SRS trên tay thật, 50 episode, success do người chấm                                                                                          | Tay thật, critic khi đã ổn                         | So với #1                                                                                                            |

Lưu ý triển khai:

- Pipeline HIL-SERL của LeRobot (SAC actor Gaussian trong không gian end-effector) **không load plugin NexArm** (xem `AGENTS.md`), và không dùng DEM làm actor. RL cho DEM phải viết trong plugin, ví dụ một module `rl/` trong `lerobot_policy_dem`, chạy trên env của `lerobot_env_nexarm`.
- Điểm móc cho nhóm 2 là `DEMPolicy._initial_noise`, hiện đã có các chế độ `random|zero|fixed`. Có thể thêm chế độ "actor".
- Rollout engine RTC gọi `predict_action_chunk` và bỏ qua history. Rollout để thu dữ liệu RL nên chạy bằng engine đồng bộ.
- MeanFlow JVP mới chỉ được kiểm tra trên một GPU. SFG và QF3 không cần JVP trong actor update (chỉ cần decode một bước), nhưng AWR (#1) vẫn dùng loss MeanFlow đầy đủ.
