# Method: From One-Step MeanFlow (`e0`) to Dual-Rate Phase-Locked Execution (`v3.1`)

Tài liệu này trình bày chi tiết kiến trúc và cơ sở toán học của chuỗi mô hình **DEM (`e0`) → Clock-DEM (`v2`) → PhaseLock-DEM (`v3` / `v3.1`)** theo chuẩn mục **Section 3: Method** của bài báo khoa học (kèm ký hiệu toán học, kích thước tensor thực tế trên SWEEP-80, hàm mất mát và thuật toán suy luận).

---

## 3.1. Problem Formulation & Notation

Tại mỗi bước điều khiển $k$ (tần số $f_c = 20\,\text{Hz}$), robot nhận quan sát đa phương thức:
$$o_k = \big(I_k^{\text{ext}},\, I_k^{\text{wrist}},\, p_k,\, \mathcal{L}\big)$$
trong đó:
- $I_k^{\text{ext}}, I_k^{\text{wrist}} \in [0,1]^{3 \times 224 \times 224}$ là ảnh RGB từ camera ngoài (exterior) và camera cổ tay (wrist).
- $p_k = [q_k,\, g_k,\, \tilde{v}_k] \in \mathbb{R}^{9}$ là vector trạng thái (proprioception) gồm 7 góc khớp tay $q_k \in \mathbb{R}^7$, độ mở kẹp $g_k \in [0,1]$, và tốc độ băng chuyền đã chuẩn hóa $\tilde{v}_k = (|v_{\text{belt}}| - 0.25) / 0.15$ (chuẩn hóa z-score theo thống kê tập huấn luyện).
- $\mathcal{L}$ là câu lệnh ngôn ngữ mô tả tác vụ (instruction).

Mục tiêu của policy $\pi_\theta$ là sinh chuỗi hành động $X = [a_0, \dots, a_{H-1}] \in \mathbb{R}^{H \times A}$ với chân trời $H = 16$ bước và số chiều hành động $A = 8$ (7 vị trí khớp đích $a^{\text{arm}} \in \mathbb{R}^7$ và 1 lệnh kẹp $a^{\text{grip}} \in \mathbb{R}$).

---

## 3.2. Shared Multimodal Encoders & Global Conditioning (`e0` – `v3.1`)

Tất cả các phiên bản dùng chung hệ thống encoder và cơ chế điều kiện hóa toàn cục (**Global Conditioning**):

1. **Vision Encoder:** **DINOv3 ConvNeXt-Base** (fine-tuned, `bf16` autocast, $\text{lr} = 2.5 \times 10^{-5}$). Với mỗi camera $224 \times 224$, ta trích xuất bản đồ đặc trưng tại `stage3` kích thước $14 \times 14 \times 512$ ($196$ token/view). Hai camera ghép lại tạo thành $N_v = 392$ vision tokens $V \in \mathbb{R}^{392 \times 512}$.
2. **Language Encoder:** **NeoBERT đóng băng (frozen)** mã hóa câu lệnh $\mathcal{L}$ thành $N_\ell = 32$ token $L \in \mathbb{R}^{32 \times 768}$.
3. **Cross-Attention Context & Global AdaLN Vector:**
   - Ngữ cảnh cross-attention $\text{ctx} \in \mathbb{R}^{(392 + 32 + 1) \times D}$ chứa toàn bộ token ảnh, ngôn ngữ và 1 token trạng thái.
   - Do $392$ token ảnh áp đảo $32$ token ngôn ngữ và $1$ token trạng thái trong cross-attention, ta xây dựng thêm vector điều kiện toàn cục $g \in \mathbb{R}^{D}$ bằng $K_\ell = 4$ query học được $Q_\ell \in \mathbb{R}^{4 \times D}$:
     $$g = \text{MLP}_{\text{zero}}\!\Big(\text{LN}\big([\text{CrossAttn}(Q_\ell, L W_L)\;\|\; p_k W_p]\big)\Big)$$
   - Vector $g$ được cộng trực tiếp vào embedding khoảng thời gian MeanFlow $c = e_r(r) + e_t(t) + g$ để điều biến (modulate) **mọi block DiT** qua AdaLN. Lớp cuối của $\text{MLP}_{\text{zero}}$ khởi tạo bằng $0$ để giữ nguyên điểm khởi đầu của backbone gốc.

---

## 3.3. Baseline `e0`: One-Step MeanFlow Policy (`61.82%`)

Phiên bản nền `e0` sử dụng **MeanFlow Token Head (`new100m`, ~107M tham số, fp32)** dự đoán trực tiếp trường vận tốc trung bình $u_\theta(z_t, r, t \mid \text{cond}) \in \mathbb{R}^{16 \times 8}$ trên đường nội suy tuyến tính $z_t = (1 - t) x + t \epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$, $0 \le r \le t \le 1$).

- **Huấn luyện (MeanFlow Identity + Dispersive Regularization):**
  $$u_{\text{target}} = v - (t - r)\,\frac{d}{dt}\,u_\theta(z_t, r, t), \qquad v = \epsilon - x$$
  $$\mathcal{L}_{e0} = \mathbb{E}\Big[\|u_\theta(z_t, r, t) - \text{sg}(u_{\text{target}})\|_2^2\Big] + \lambda_{\text{disp}}\,\mathcal{L}_{\text{disp}}(h_{\text{mid}})$$
  với tỉ lệ `ratio_r_eq_t = 0.5` (50% mẫu là flow matching thường $r=t$), $\lambda_{\text{disp}} = 0.25$, tính đạo hàm toàn phần bằng Jacobian-Vector Product (`torch.func.jvp`).
- **Suy luận 1 bước ($\text{NFE} = 1$, Open-Loop):**
  $$\hat{X} = \epsilon - u_\theta(\epsilon, 0, 1 \mid \text{cond}) \in \mathbb{R}^{16 \times 8}$$
  Robot thực thi **8 bước open-loop** đầu tiên rồi mới gọi lại mô hình.

```mermaid
flowchart LR
    subgraph obs_e0["Multimodal Input (t0)"]
        v0["2 Views 224x224 -> DINOv3 Stage3 (392x512)"]
        l0["Instruction -> Frozen NeoBERT (32x768)"]
        p0["Proprio + Belt Speed (9D)"]
    end

    subgraph cond_e0["Global Conditioning"]
        ctx0["Context ctx (425xD)"]
        g0["Global Vector g (D) via 4 Lang Queries + Proprio"]
    end

    subgraph mf_e0["MeanFlow DiT Head (new100m, 107M)"]
        z0["Noise z0 (16x8)"]
        dit0["DiT Blocks (AdaLN(r,t,g) + CrossAttn(ctx))"]
        u0["Average Velocity u(z, r, t) (16x8)"]
        x0["1-Step Sample: x_hat = z0 - u(z0, 0, 1)"]
    end

    v0 --> ctx0
    l0 --> ctx0
    l0 --> g0
    p0 --> ctx0
    p0 --> g0
    ctx0 --> dit0
    g0 --> dit0
    z0 --> dit0 --> u0 --> x0
```

**Điểm yếu cốt lõi:** Hình học quỹ đạo và nhịp độ thời gian bị trộn lẫn (entangled) trong cùng tensor $16 \times 8$. Khi tốc độ băng chuyền thay đổi gấp $4\times$ ($0.10 \to 0.40\,\text{m/s}$), cùng một quỹ đạo hình học phải được biểu diễn bởi các mẫu hành động hoàn toàn khác nhau.

---

## 3.4. Version `v2`: Clock-DEM v2 — Geometry/Timing Factorized MeanFlow (`70.64%`, `+8.82 pp`)

Clock-DEM `v2` (`CurveClockVelocityHead`) tách biệt tường minh **Đường cong hình học (Spatial Curve)** và **Đồng hồ tiến độ (Temporal Clock)** trong đầu ra MeanFlow:

### (a) Observation-Only Unclamped Clock $\phi_{\text{nom}}$
Từ ngữ cảnh $(\text{ctx}, g)$ tại $t_0$ (hoàn toàn **độc lập với nhiễu $z_t$** nên đồng hồ là tất định theo quan sát), ta dùng $K = 5$ clock queries $Q_\phi \in \mathbb{R}^{5 \times D}$:
$$h_\phi = \text{MLP}_\phi\Big([\text{CrossAttn}(Q_\phi + g, \text{ctx})\;\|\; g]\Big)$$
$$\ell = W_\phi h_\phi \in \mathbb{R}^{5} \xrightarrow{\text{linear interp}} \tilde{\ell} \in \mathbb{R}^{15}, \qquad \Delta\phi_j = \varepsilon + (1 - 15\varepsilon)\,\text{softmax}(\tilde{\ell})_j$$
Để cho phép mô hình tự co/giãn độ dài tiến độ theo tốc độ băng chuyền, ta dự đoán thêm **chân trời không bị khóa (unclamped horizon)** $\alpha \in (\alpha_{\min}, 1)$ với $\alpha_{\min} = 0.25$:
$$\alpha = \alpha_{\min} + (1 - \alpha_{\min})\,\sigma\big(w_\alpha^\top h_\phi + 1.5\big), \qquad \phi_{\text{nom}}[h] = \alpha \sum_{j=1}^{h} \Delta\phi_j, \quad h \in \{0, \dots, 15\}$$
trong đó $\phi_{\text{nom}}[0] = 0 < \phi_{\text{nom}}[1] < \dots < \phi_{\text{nom}}[15] = \alpha \le 1$.

### (b) Cubic B-Spline Geometry + Gripper Decoupling
Đầu ra thô của DiT $q = \text{out}(h) \in \mathbb{R}^{16 \times 8}$ được tách thành 7 khớp tay $q_{\text{arm}} \in \mathbb{R}^{16 \times 7}$ và 1 chiều kẹp $q_{\text{grip}} \in \mathbb{R}^{16 \times 1}$ (`curve_exclude_dims = [7]`):
- **7 khớp tay:** Chiếu qua ma trận giả nghịch đảo cố định $F = B_{\text{cubic}}(u_{\text{unif}})^+ \in \mathbb{R}^{12 \times 16}$ để thu $L = 12$ điểm điều khiển B-spline bậc 3 (clamped open-uniform):
  $$C = F\, q_{\text{arm}} \in \mathbb{R}^{12 \times 7}, \qquad \hat{x}_{\text{arm}}[h] = B_{\text{cubic}}(\phi_{\text{nom}}[h])\, C$$
- **Kẹp (Gripper):** Giữ nguyên $\hat{x}_{\text{grip}} = q_{\text{grip}}$ không đi qua B-spline để tránh làm mượt hoặc overshoot tại bước đóng/mở kẹp nhị phân.

### (c) Singularity-Free Hybrid $x/v$ MeanFlow Parameterization
Thay vì công thức $x$-prediction thuần $u = (z - \hat{x})/t$ (gây bùng nổ kỳ dị $1/t$ và $1/t^2$ khi tính JVP ở $t \to 0$), `CurveClockVelocityHead` bổ sung một nhánh vận tốc phụ $v_{\text{aux}}(z, r, t)$ và trộn bậc hai:
$$u_\theta(z, r, t) = t\,(z - \hat{x}) + (1 - t^2)\,v_{\text{aux}}(z, r, t)$$
Công thức này đạt **3 tính chất đại số đồng thời**:
1. **Exact 1-step decoding tại $t = 1$:** $1 - t^2 = 0 \implies \epsilon - u_\theta(\epsilon, 0, 1) = \hat{x}$ chính xác tuyệt đối, không rò rỉ nhiễu Gaussian và nằm chính xác trên đường cong B-spline.
2. **Không kỳ dị tại $t \to 0$:** $u_\theta \to v_{\text{aux}}$ trơn tru, JVP ổn định hoàn toàn.
3. **Điểm bất động chính xác:** Khi $\hat{x} = x^*$ và $v_{\text{aux}} = \epsilon - x^* = v$, ta có $z - x^* = t v \implies u = t(tv) + (1-t^2)v = v$.

### (d) Hàm mất mát `v2`
$$\mathcal{L}_{v2} = \mathcal{L}_{\text{MeanFlow}} + \lambda_{\text{disp}}\,\mathcal{L}_{\text{disp}} + \lambda_{\text{act}}\,\|\hat{x} - X\|_2^2 + \lambda_{\text{kl}}\,\text{KL}\!\big(\Delta\phi \,\|\, \text{Unif}(15)\big)$$
với $\lambda_{\text{act}} = 1.0$, $\lambda_{\text{kl}} = 0.05$ (`v2_unclamped_mse`).

```mermaid
flowchart LR
    subgraph cond2["Shared Conditioning (t0)"]
        c2["(ctx, g) from DINOv3 + NeoBERT + Proprio(9D)"]
    end

    subgraph clk2["Observation-Only Unclamped Clock"]
        qphi["5 Clock Queries -> CrossAttn(ctx, g)"]
        sm["Softmax(15) + Cumsum"]
        alp["Horizon alpha in [0.25, 1.0]"]
        phi2["phi_nom (16) = alpha * cumsum"]
        qphi --> sm --> phi2
        qphi --> alp --> phi2
    end

    subgraph geo2["Hybrid x/v Curve Head"]
        h2["DiT Hidden h(z, r, t, cond)"]
        cpts["Arm q_arm (16x7) -> F (12x16) -> Ctrl Pts C (12x7)"]
        bs["B_cubic(phi_nom) * C -> x_arm (16x7)"]
        gr["Gripper x_grip = q_grip (16x1) Unsmoothed"]
        vx["Aux Velocity Head -> v_aux (16x8)"]
        hyb["Hybrid Velocity: u = t*(z - x) + (1 - t^2)*v_aux"]
        h2 --> cpts --> bs
        h2 --> gr
        h2 --> vx --> hyb
        bs --> hyb
        gr --> hyb
    end

    c2 --> qphi
    c2 --> h2
    phi2 --> bs
```

---

## 3.5. Version `v3` & `v3.1`: PhaseLock-DEM — Dual-Rate Closed-Loop Execution

Dù `v2` đạt `70.64%`, nó vẫn thực thi **open-loop 8 bước** sau mỗi lần gọi planner. **PhaseLock-DEM (`v3` / `v3.1`)** tách thực thi thành **2 vòng lặp tốc độ khác nhau (Dual-Rate)**:
- **Slow Planner ($\approx 2\text{--}3\,\text{Hz}$, ~25 ms):** `CurveClockVelocityHead` sinh 1 lần đường cong liên tục $(C, K_{\text{grip}}, \phi_{\text{nom}}, \alpha)$ và nén ngữ cảnh neo $f_{\text{anc}} = \text{MLP}([\overline{\text{ctx}} \,\|\, g]) \in \mathbb{R}^{128}$.
- **Fast Phase Servo ($20\,\text{Hz}$, ~1 ms):** Mạng nhẹ theo dõi pha thực thi $s_k \in [0, 1]$ ở mỗi tick điều khiển dựa trên biến thiên ảnh trực tiếp, proprioception và hình học Frenet-Serret của đường cong đang chạy.

### (a) Kiến trúc `FastPhaseServo` (~0.4M tham số, ~1 ms/step)

1. **Fast Visual Motion Encoder (`FastVisualMotionEncoder`):**
   - Hạ độ phân giải ảnh mỗi camera xuống $64 \times 64$ bằng nội suy song tuyến.
   - Ghép tensor chuyển động 9 kênh cho mỗi camera $m \in \{\text{ext}, \text{wrist}\}$:
     $$M_k^{(m)} = \big[I_k^{(m)},\; I_k^{(m)} - I_{t_0}^{(m)},\; I_k^{(m)} - I_{k-1}^{(m)}\big] \in \mathbb{R}^{9 \times 64 \times 64}$$
   - Đưa qua 4 lớp `Conv2d(3x3) + GroupNorm(8) + SiLU` với kênh $9 \to 32 \to 64 \to 96 \to 64$ (stride $2, 2, 2, 1$) ra feature map $F_k^{(m)} \in \mathbb{R}^{64 \times 8 \times 8}$.
   - Trích xuất tọa độ không gian bằng **2D Spatial Softmax** ($\mathbb{R}^{128}$) ghép với Global Average Pooling ($\mathbb{R}^{64}$) $\Rightarrow 192$-D/camera $\xrightarrow{\text{Linear+LN+SiLU}} f_{\text{vis}} \in \mathbb{R}^{128}$.

2. **Frenet-Serret Curve Geometry Features:**
   Tại pha tiên nghiệm (prior phase) $\tilde{s}_k$, đánh giá giải tích vị trí và đạo hàm tiếp tuyến của B-spline bậc 3:
   $$q_{\text{plan}} = B_{\text{cubic}}(\tilde{s}_k)\,C \in \mathbb{R}^7, \qquad \dot{q}_{\text{plan}} = B'_{\text{cubic}}(\tilde{s}_k)\,C \in \mathbb{R}^7$$
   Tính sai số vị trí $e = q_k - q_{\text{plan}}$ và chiếu lên hệ tọa độ tiếp tuyến / pháp tuyến (Frenet-Serret) của quỹ đạo:
   $$e_{\parallel} = \text{clip}\!\left(\frac{\langle e,\, \dot{q}_{\text{plan}} \rangle}{\|\dot{q}_{\text{plan}}\|_2^2 + 10^{-3}},\, -1,\, 1\right), \qquad e_{\perp} = \big\|e - e_{\parallel}\,\dot{q}_{\text{plan}}\big\|_2$$
   Trong đó $e_{\parallel}$ đo trực tiếp độ sớm/trễ dọc theo quỹ đạo, còn $e_{\perp}$ đo độ lệch vuông góc khỏi đường cong (tín hiệu để replan).

3. **Residual Phase & Replan-Error Heads:**
   Ghép toàn bộ đặc trưng ($310$-D cho SWEEP-80):
   $$\psi_k = \big[f_{\text{vis}},\; f_{\text{anc}},\; p_k,\; p_k - p_{t_0},\; p_k - p_{k-1},\; q_{\text{plan}},\; \dot{q}_{\text{plan}},\; e,\; \tilde{s}_k,\; \Delta s_{\text{nom}},\; \alpha,\; \alpha - \tilde{s}_k,\; e_{\parallel},\; e_{\perp}\big]$$
   Đưa qua `LN + Linear(310, 256) + SiLU` và **2 Pre-LN Residual MLP blocks** ($256 \to 256$), cuối cùng tách 2 đầu ra:
   $$\Delta s_k = \delta_{\max}\tanh\!\big(w_s^\top h_k + b_s\big) \;\;(\text{zero-init},\; \delta_{\max} = 0.35), \qquad \hat{e}_k = \text{softplus}\!\big(w_e^\top h_k + b_e\big)$$

4. **Phase-Coupled Action Evaluation:**
   - 7 khớp tay: $a_k^{\text{arm}} = B_{\text{cubic}}(s_k)\,C$.
   - Kẹp (Gripper): với `v3_phaselock` (`curve_phase_direct = True`), dùng **piecewise-linear hat basis** $a_k^{\text{grip}} = B_{\text{linear}}(s_k, 16)\,K_{\text{grip}}$ (đảm bảo $0$ overshoot trên chuyển trạng thái nhị phân và đồng bộ chặt với pha $s_k$); với `v3_stage2` (`curve_phase_direct = False`), nội suy tuyến tính tại pha chuẩn hóa $s_k / \alpha$.

```mermaid
flowchart TB
    subgraph slow_v3["Slow Planner (~2-3 Hz, ~25 ms)"]
        s1["DINOv3 + NeoBERT + Proprio at t0"]
        s2["CurveClockVelocityHead (NFE=1)"]
        s3["Plan Cache: C (12x7), K_grip (16x1), phi_nom (16), alpha, f_anc (128D)"]
        s1 --> s2 --> s3
    end

    subgraph fast_v3["FastPhaseServo (20 Hz, ~1 ms, ~0.4M params)"]
        v1["64x64 Motion Tensor [I_k, I_k-I_t0, I_k-I_{k-1}] (9ch x 2 cams)"]
        v2["4-Layer Conv-GN-SiLU + SpatialSoftmax2d + AvgPool -> f_vis (128D)"]
        g1["Frenet-Serret at s_tilde: q_plan, q_dot, e, e_par, e_perp"]
        m1["Concat 310D -> LN + 2x Residual MLP (256D)"]
        o1["delta_s = 0.35*tanh(.) (Zero-Init)"]
        o2["pred_err = softplus(.)"]
        v1 --> v2 --> m1
        g1 --> m1
        m1 --> o1
        m1 --> o2
    end

    subgraph rt_v3["PhaseLockRuntime (20 Hz Control Loop)"]
        r1["Prior: s_tilde = s_{k-1} + (phi_nom[m] - phi_nom[m-1])"]
        r2["v3.1 Step Bound: delta_s_hat = clip(delta_s, -0.04, +0.04)"]
        r3["Monotone Phase: s_k = clamp(max(s_{k-1}, s_tilde + delta_s_hat), 0, 1)"]
        r4["Decode: a_k = eval_curve_at_phase(C, K_grip, s_k)"]
        r5{"Replan? s_k >= 0.5*alpha OR pred_err > 0.35 OR steps >= 12"}
        r1 --> g1
        o1 --> r2 --> r3 --> r4
        r3 --> r5
        o2 --> r5
    end

    s3 --> g1
    s3 --> r4
    r5 -- "Trigger Slow Replan (Sync or Async Latency L)" --> slow_v3
    r5 -- "Continue on Curve" --> r1
```

---

### (b) Thuật toán suy luận Dual-Rate (`Algorithm 1: PhaseLockRuntime`)

```text
Algorithm 1: Dual-Rate Phase-Locked Execution (v3.1)
Input:  Live observation (I_k, p_k), slow planner S, fast servo F,
        latency L >= 0, replan ratio rho = 0.50, err thresh tau_e = 0.35,
        step bound delta_step = 0.04, min_steps = 2, max_steps = 12.
--------------------------------------------------------------------------------
1:  if no active plan then
2:      (C, K_grip, phi_nom, alpha, f_anc) <- S(I_k, p_k)
3:      Adopt plan at anchor (I_k, p_k), m <- 0, s_k <- 0.0
4:  else if async pending plan arrives (step >= t_ready) then
5:      Adopt pending plan with age a = step - t_issue, m <- a
6:      s_tilde <- phi_nom[min(a, H-1)]
7:      (s_pred, e_hat) <- F(s_tilde, I_k, p_k, plan)       # full delta_max=0.35 catch-up
8:      s_k <- clamp(s_pred, 0, 1)
9:  else
10:     m <- m + 1;  ds_nom <- phi_nom[min(m, H-1)] - phi_nom[min(m-1, H-1)]
11:     s_tilde <- clamp(s_{k-1} + ds_nom, 0, 1)
12:     (s_pred, e_hat) <- F(s_tilde, I_k, p_k, plan)
13:     delta_hat <- clip(s_pred - s_tilde, -delta_step, +delta_step)   # v3.1 stability bound
14:     s_k <- clamp(max(s_{k-1}, s_tilde + delta_hat), 0, 1)
15:     if no pending plan and (
            (steps_since_swap >= min_steps and (s_k >= rho * alpha or e_hat > tau_e))
            or m >= max_steps
        ) then
16:         new_plan <- S(I_k, p_k)
17:         if L == 0:  Adopt new_plan at (I_k, p_k), m <- 0, s_k <- 0.0
18:         else:       Queue pending (t_ready = step + L, new_plan, I_k, p_k, t_issue = step)
19: return a_k = eval_curve_at_phase(C, K_grip, s_k)
```

---

### (c) Huấn luyện Offline 5 Chế độ (`v3.1` vs `v3`)

Để `FastPhaseServo` học theo dõi vòng kín mà **không cần tương tác online với môi trường**, từ mỗi cửa sổ demo $(I_{t_0+d}, p_{t_0+d}, a_{t_0+d})$ ta chiếu từng hành động thực $a^{\text{arm}}_{t_0+d}$ lên đường cong $C$ để tìm pha đích $s^*_d$ và độ lệch hình học $r^*_d$:
$$(s^*_d,\, r^*_d) = \arg\min_{s \in [0, \alpha]} \big\|B_{\text{cubic}}(s)\,C - a^{\text{arm}}_{t_0+d}\big\|_2^2 + 0.05\,(s - \phi_{\text{nom}}[d])^2$$

| Chế độ huấn luyện | Cặp quan sát `(prev, cur)` | Prior $\tilde{s}$ | Proprioception | Mục tiêu học |
|---|---|---|---|---|
| **Regime 0: On-Track *(mới ở `v3.1`)*** | Cả 8 cặp liên tiếp `0→1 ... 7→8` | $\phi_{\text{nom}}[d]$ (không jitter) | Live $p_d + \mathcal{N}(0, 0.005^2)$ | Giữ $\Delta s \approx 0$ khi nominal clock chính xác (phạt thêm $\lambda_\delta \|\Delta s\|_1$) |
| **Regime 1: Desync Tracking** | Cả 8 cặp liên tiếp `0→1 ... 7→8` | $\text{clip}(s^*_d + \mathcal{U}(-0.20, 0.20), 0, \alpha)$ | Desync (40% lag, 30% anchor, 30% live) | Sửa lệch pha do nhiễu hoặc trôi pha |
| **Regime 2: Pause / Static Hold** | `idx → idx` (anchor, mid, end) | $\min(s^*_d + \mathcal{U}(0, 0.18), \alpha)$ | Live $+ \mathcal{N}(0, 0.02^2)$ | Đứng yên giữ pha khi băng chuyền dừng |
| **Regime 3: Latency / Skip Catch-Up** | 4 cặp nhảy 2 bước `0→2, 2→4, 4→6, 6→8` | $\max(s^*_d - \mathcal{U}(0.05, 0.30), 0)$ | Desync | Nhảy bù pha khi plan đến trễ $L$ bước hoặc băng tăng tốc |
| **Regime 4: Off-Curve Negatives** | Ảnh & proprio đảo batch (`roll(1)`) | $\phi_{\text{nom}}[d]$ | Rolled $p$ | Chỉ giám sát $\hat{e}_k \to r_{\text{neg}}$ để kích hoạt adaptive replan |

**Hàm mất mát tổng của `FastPhaseServo` (`v3.1`):**
$$\mathcal{L}_{\text{servo}} = \underbrace{\|\hat{s} - s^*\|_1}_{\text{phase L1}} + \underbrace{\|B_{\text{cubic}}(\hat{s}) C - a^{\text{arm}}\|_2^2}_{\text{curve action MSE}} + 0.5\,\underbrace{\|\hat{a}^{\text{grip}}(\hat{s}) - a^{\text{grip}}\|_2^2}_{\text{gripper MSE}} + 0.5\,\underbrace{\|\hat{e} - r^*\|_1}_{\text{replan err L1}} + \underbrace{0.05\,\|\hat{s}_{\text{on}} - \phi_{\text{nom}}\|_1}_{\text{v3.1 on-track } |\Delta s|}$$

- **Vì sao `v3` cũ thất bại ở tốc độ cao ($0.40\,\text{m/s}$) và `v3.1` khắc phục triệt để:**
  1. `v3` cũ dùng `obs_deltas = [0, 1, 3, 4, 7, 8]` (thiếu bước `2, 5, 6`), khiến mọi bước `on_curve = 2, 5, 6` trở thành OOD cho transition 1-step và gây nhảy/phanh $\Delta s \in [-0.12, +0.09]$. `v3.1` dùng **`obs_deltas = [0, 1, 2, 3, 4, 5, 6, 7, 8]`** phủ kín cả 8 cặp 1-step.
  2. `v3` cũ không có **Regime 0 (On-Track)** và không có **`max_step_delta = 0.04`**, khiến nhiễu $\Delta s$ tích lũy trong vòng kín. Sau khi nâng cấp lên `v3.1`, kết quả trên `BeltSwap_0.40` tăng vọt từ **`15% → 90%` (`+75 pp`)** và `BeltSwap_0.30` đạt **`95%`** (vượt cả `v2_unclamped_mse` `90%`).

---

## 3.6. Tóm tắt cấu hình & siêu tham số thực nghiệm (SWEEP-80)

| Cấu hình | `e0` | `v2_unclamped_mse` | `v31_stage2` | `v31_phaselock` |
|---|---|---|---|---|
| Backbone | DINOv3 ConvNeXt-B + NeoBERT | DINOv3 ConvNeXt-B + NeoBERT | Frozen `v2` Slow Planner | Joint DINOv3 + Head + Servo |
| Action Head | `new100m` Velocity MeanFlow | `CurveClockVelocityHead` | Frozen `v2` + `FastPhaseServo` | `CurveClockVelocityHead` + `FastPhaseServo` |
| Clock & Alignment | None | `obs` unclamped ($\alpha_{\min}=0.25$) | Frozen `v2` clock | `obs` unclamped + $\lambda_{\text{align}}=0.5$ |
| Gripper Coupling | Joint with arm | Excluded (`dim 7`) | `s / alpha` linear interp | `curve_phase_direct=True` (`B_linear(s)`) |
| Training Steps / Batch | `200k` / `bs=32` | `200k` / `bs=32` | `50k` / `bs=32` (`lr=3e-4`) | `200k` / `bs=32` (`lr=5e-5 / 2.5e-5`) |
| Obs Deltas (`T_obs`) | `[0]` (`1` frame) | `[0]` (`1` frame) | `[0..8]` (`9` frames) | `[0..8]` (`9` frames) |
| Inference Execution | Open-loop `8` steps | Open-loop `8` steps | Dual-rate `PhaseLockRuntime` (`δ=0.04`) | Dual-rate `PhaseLockRuntime` (`δ=0.04`) |
| SWEEP-80 (`g13`) | **`61.82%`** (full) | **`70.64%`** (full) | `70.19%` (`32/80` tasks, đang chạy) | Đang chạy (`200k` train xong, `servo_loss=0.032`) |
