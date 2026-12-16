#!/usr/bin/env python3
"""Build a self-contained forensic analysis report from SWEEP-80 logs.

Usage:
    /home/25thanh.tk/code/SWEEP-Bench/.venv/bin/python experiments/261202-dem-clock-sweep80/analysis_report/build_report.py [--force-videos]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SWEEP_OUT = Path("/mnt/disk1/backup_user/25thanh.tk/sweep80_outputs")
STRESS_OUT = SWEEP_OUT / "stress_test_v2_vs_v31"
DATASET_ROOT = Path("/mnt/disk1/backup_user/25thanh.tk/sweep80")
RANGES_JSON = Path("/home/25thanh.tk/data/sweep_meta/meta/ranges.json")
SUBSETS_JSON = Path("/home/25thanh.tk/code/SWEEP-Bench/data/task_subsets.json")

PLOTS_DIR = HERE / "plots"
DATA_DIR = HERE / "data"
VIDEOS_DIR = HERE / "videos"
POSTERS_DIR = VIDEOS_DIR / "posters"
FRAMES_DIR = VIDEOS_DIR / "frames"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

SPEEDS_G13 = [
    "0.10",
    "0.125",
    "0.15",
    "0.175",
    "0.20",
    "0.225",
    "0.25",
    "0.275",
    "0.30",
    "0.325",
    "0.35",
    "0.375",
    "0.40",
]
SPEEDS_4 = ["0.10", "0.20", "0.30", "0.40"]
ACCEL_NEG = ["0.25a-0.04", "0.30a-0.07"]
ACCEL_POS = ["0.25a+0.04", "0.30a+0.07"]
ACCEL_ALL = ["0.25a+0.04", "0.25a-0.04", "0.30a+0.07", "0.30a-0.07"]

G13_MODELS = [
    ("e0", "e0 (DEM Baseline)", "eval_e0_new100m_s1000_sub80_g13", "#64748b"),
    ("v2", "v2_unclamped_mse (Clock-DEM v2)", "eval_v2_unclamped_mse_new100m_s1000_sub80_g13", "#2563eb"),
    ("v31s2", "v31_stage2 (PhaseLock S2)", "eval_v31_stage2_new100m_s1000_sub80_g13", "#059669"),
    ("v31pl", "v31_phaselock (PhaseLock E2E)", "eval_v31_phaselock_new100m_s1000_sub80_g13", "#d97706"),
]

STRESS_ARMS = [
    ("v31s2_lat2", "v31_stage2 PhaseLock (L=2)", "eval_v31s2_lat2_sub20", "L=2 (0.10s)", "#059669"),
    ("v2_async_lat2", "v2 async N=8 (L=2)", "eval_v2_async_lat2_sub20", "L=2 (0.10s)", "#ef4444"),
    ("v2_conc_lat2", "v2 concurrent N=8 (L=2)", "eval_v2_conc_lat2_sub20", "L=2 (0.10s)", "#f97316"),
    ("v2_laas_lat2", "v2 LAAS N=16 (L=2)", "eval_v2_laas_lat2_sub20", "L=2 (0.10s)", "#2563eb"),
    ("v31s2_lat4", "v31_stage2 PhaseLock (L=4)", "eval_v31s2_lat4_sub20", "L=4 (0.20s)", "#059669"),
    ("v2_async_lat4", "v2 async N=8 (L=4)", "eval_v2_async_lat4_sub20", "L=4 (0.20s)", "#ef4444"),
    ("v2_conc_lat4", "v2 concurrent N=8 (L=4)", "eval_v2_conc_lat4_sub20", "L=4 (0.20s)", "#f97316"),
    ("v2_laas_lat4", "v2 LAAS N=16 (L=4)", "eval_v2_laas_lat4_sub20", "L=4 (0.20s)", "#2563eb"),
    ("v31s2_accel", "v31_stage2 PhaseLock (Accel L=0)", "eval_v31s2_accel_sub20", "Accel (L=0)", "#059669"),
    ("v2_accel", "v2_unclamped_mse (Accel L=0)", "eval_v2_accel_sub20", "Accel (L=0)", "#2563eb"),
    (
        "v31s2_accel_lat4",
        "v31_stage2 PhaseLock (Accel+L=4)",
        "eval_v31s2_accel_lat4_sub20",
        "Accel+L=4",
        "#059669",
    ),
    (
        "v2_laas_accel_lat4",
        "v2 LAAS N=16 (Accel+L=4)",
        "eval_v2_laas_accel_lat4_sub20",
        "Accel+L=4",
        "#2563eb",
    ),
    (
        "v2_async_accel_lat4",
        "v2 async N=8 (Accel+L=4)",
        "eval_v2_async_accel_lat4_sub20",
        "Accel+L=4",
        "#ef4444",
    ),
]

SHOWCASE_TASKS = [
    {
        "task": "SideInsert",
        "tag": "Clock-DEM v2 Vượt Trội (+78.1 pp vs e0)",
        "badge": "ok",
        "pair_prefix": "pair_01_SideInsert",
        "pair_desc": "v2 (PASS 54st, 88.5%) vs e0 (FAIL 118st, 10.4%) @ v=0.30, ep=0, seed=1000",
        "cause": (
            "Task đòi hỏi đút thanh vào rãnh bên của khối đang chạy trên băng tải với đồng thời 2 ràng buộc khắc nghiệt trong "
            "`conveyor_side_insert/env.py`: `comoving` (`rel_speed < thresh`) và `v_slip = |v_y(block) - v_belt| < v_tol`. "
            "Trong video live rollout (khung hình 65%), model `e0` không có observation-conditioned clock nên hạ đầu thanh lệch nhịp khi khối trượt qua, làm rơi chốt xanh xuống mặt bàn dưới băng tải (`early_fail=118`, 213/260 tập `early_fail`). "
            "Trái lại `v2` & `v31` khớp vận tốc qua `CurveClockVelocityHead`, đút thanh ngọt ở bước 54 (`closest_off=-1.2cm`, đạt 87.3–88.5%)."
        ),
        "fix": "Đã giải quyết triệt để bởi `Clock-DEM v2` (`curve_vel + obs clock + clock_horizon_min=0.25`); `v31` bảo toàn nguyên vẹn (`87.7%`).",
    },
    {
        "task": "PinRelease",
        "tag": "Điểm Rơi Lớn Nhất Của v31_stage2 ở L=0 (-23.5 pp)",
        "badge": "warn",
        "pair_prefix": "pair_02_PinRelease",
        "pair_desc": "v2 (PASS 66st, 62.7%) vs v31_stage2 (FAIL 119st, 39.2%) @ v=0.30, ep=1, seed=1000",
        "cause": (
            "Trong `conveyor_pin_release/env.py`, predicate có latch vĩnh viễn cực nhạy: `never_lifted = ~_carrier_ever_lifted` "
            "(`|carrier_z - deck_z| <= _carrier_lift_tol`) cùng `flap_hinged & pin_withdrawn & pin_held`. "
            "Telemetry `--record-contact` bắt quả tang nguyên nhân trực tiếp: `v2` rút chốt êm (`contact_step=null`, PASS step 66), trong khi `v31_stage2` bị va chạm tiếp xúc mạnh ở bước 45 (`contact@st45, +2.1cm`) do rung pha servo 20 Hz, làm khay kẹp bị xô lệch/nghiêng trên băng (nhìn rõ ở khung 65%) và kích hoạt vĩnh viễn `_carrier_ever_lifted` (`FAIL 119st`). "
            "Đáng chú ý, `v31_phaselock` train joint gỡ lại được +8.9 pp (`48.1%`) nhờ slow head thích nghi với servo."
        ),
        "fix": "Thêm deadzone `|delta_s| < 0.015` khi `on_track` ở `L=0` hoặc giảm `max_step_delta` trong vùng tiếp xúc êm.",
    },
    {
        "task": "SelectorSet",
        "tag": "Giới Hạn Của Warp Clock E2E (-54.2 pp ở v31pl)",
        "badge": "bad",
        "pair_prefix": "pair_09_SelectorSet",
        "pair_desc": "v2 (PASS 79st, 76.5%) vs v31_phaselock E2E (FAIL 118st, 22.3%) @ v=0.30, ep=1, seed=1000",
        "cause": (
            "Trong `conveyor_selector_set/env.py`, cần đẩy con trượt dừng khít đúng rãnh đích (`|s - target_y| < _well_tol`) rồi thả tay (`hands_off`). "
            "Quan sát live rollout (khung 40–65%) và `--record-contact` cho thấy `v2` bám sát núm gạt (`min_dist=5.0cm`, `closest_u=+0.214`) và hoàn thành ở bước 79, còn `v31_phaselock` (train E2E với `clock_align=0.5` + `curve_phase_direct=true`) bị lệch pha không gian nặng nên **hụt hoàn toàn khỏi núm gạt (`min_dist=10.3cm` ở `u=-0.131`, dính `cap_replans=2`)**, để nguyên hộp trượt ra ngoài ở bước 118 (`early_fail` 190/260). "
            "`v31_stage2` giữ slow planner của `v2` nên giữ được 65.0%."
        ),
        "fix": "Giữ kiến trúc Stage-2 (`freeze_slow_planner=true`) thay vì ép `clock_align` mạnh trên slow planner đối với các task định vị rãnh tinh.",
    },
    {
        "task": "FlipLid",
        "tag": "PhaseLock Thắng Clock-DEM v2 Ngay Cả Ở L=0 (+9.2 pp)",
        "badge": "ok",
        "pair_prefix": "pair_03_FlipLid",
        "pair_desc": "v31_stage2 (PASS 79st, 58.1%) vs v2 (FAIL 123st, 48.8%) @ v=0.30, ep=6, seed=1000",
        "cause": (
            "Lật nắp hộp khớp bản lề (`conveyor_flip_lid/env.py`: `angle >= open_angle` & `pin_offset < hinge_capture`) cần tốc độ mở khớp với lực cản và góc nghiêng nắp theo thời gian thực. "
            "Trong live rollout `ep=6` (`robocasa 108`), cả 2 mô hình cùng áp sát góc `6.7 cm` ở bước 37, nhưng ở khung `65%–90%`: `v2` open-loop rút tay sớm khiến nắp cam **sập đóng trở lại (`FAIL 123st`)**, còn `v31_stage2` nhờ `FastPhaseServo` 20 Hz giữ lực đẩy nốt cung xoay bản lề cho đến khi nắp dựng thẳng hẳn (`PASS 79st`, giảm `early_fail` g13 từ 125 xuống 102)."
        ),
        "fix": "Khẳng định giá trị cốt lõi của 2-Stage: giữ hình học B-spline tối ưu của Stage-1 và chỉ học servo điều biến pha ở Stage-2.",
    },
    {
        "task": "WipeBoard",
        "tag": "Điểm Nghẽn Chung Của Cả 4 Model (~0–1.5%)",
        "badge": "bad",
        "pair_prefix": "pair_10_WipeBoard",
        "pair_desc": "v2 (FAIL 141st, 0.0%) vs v31_stage2 (FAIL 141st, 0.4%) @ v=0.25, ep=0, seed=1000",
        "cause": (
            "Live rollout của cả `v2` lẫn `v31_stage2` đều thất bại giống hệt nhau ở bước 141 (`min_dist=5.5cm`, khung `40%–65%`): cả hai tay cùng hạ giẻ lau chạm mặt bảng quanh bước 41–44, chỉ quẹt lướt 1 nhịp rồi **tự động nhấc tay lên sớm khi vết bẩn đỏ/đen trên bảng vẫn còn nguyên** (nhìn thấy rõ mảng bẩn trên tấm bảng trôi ra rìa trái ở khung 65%). "
            "Nguyên nhân cấu trúc: (1) Predicate `conveyor_wipe_board/env.py` yêu cầu `cleared` TRƯỚC khi `lifted` và khóa cứng `~_over_forced`; (2) `n_obs_steps=1, history_buckets=0` khiến model Markov 1-frame không có trí nhớ về trạng thái đã lau xong chưa nên nhấc sớm."
        ),
        "fix": "Bắt buộc cần `history_buckets > 0` / action-visual memory ngắn hạn và tín hiệu lực/proprio error tinh hơn để tránh `_over_forced`.",
    },
    {
        "task": "GapThread",
        "tag": "PhaseLock Kháng Trễ L=2 Vượt Trội (+91.3 pp vs async)",
        "badge": "ok",
        "pair_prefix": "pair_04_GapThread",
        "pair_desc": "L=2: v31_stage2 (PASS 48st, 93.8%) vs v2 async (FAIL 119st, 2.5%) @ v=0.30, ep=0",
        "cause": (
            "Thả vật chính xác vào khe giữa các thanh ngăn trên khay đang chạy (`conveyor_gap_thread/env.py`) mà không chạm vách ngăn. "
            "Ở `L=2` (`100 ms`), telemetry và khung hình live rollout (`40%`) chứng minh: `v2 async` phải đứng yên 2 step giữ action (`hold_steps`) khiến tay bị **trễ sau khay `-2.2 cm` (`min_dist=8.6cm`)**, thả trượt khối vàng khi khay đã trôi qua (`FAIL 119st`). "
            "Ngược lại `v31_stage2` bám tâm chính xác gần như bằng 0 (**`closest_off=-0.2cm`, `min_dist=6.5cm`**, `PASS 48st`), đạt **`93.8%`** (`+91.3 pp` vs async, ít hơn `4.1×` slow call so với `LAAS`)."
        ),
        "fix": "Kết quả tiêu biểu cho cơ chế 2 tần số ở độ trễ vừa (`100 ms`).",
    },
    {
        "task": "HookRail",
        "tag": "Nút Thắt Cuối Chunk Ở L=4 (LAAS 95% vs v31s2 20%)",
        "badge": "warn",
        "pair_prefix": "pair_05_HookRail",
        "pair_desc": "L=4: v2 LAAS (PASS 60st, 95.0%) vs v31_stage2 (FAIL 118st, 20.0%) @ v=0.30, ep=0",
        "cause": (
            "Móc yên lên thanh ngang đang di chuyển đòi hỏi độ chính xác pha khi đặt xuống móc. "
            "Live rollout và `srv_7.log` phơi bày đúng cơ chế gãy: `v2 LAAS` bám sát **`closest_off=-0.6cm`** (`PASS 60st`), còn `v31_stage2` bị **trễ phía sau `-2.9 cm`** và chạm trần chunk 2 lần (**`cap_replans=2`**) vì `PhaseLockRuntime` đợi `s_k >= 0.50*alpha` (step ~8) + 4 step trễ (tới step 12 mới nhận plan mới) → trong khung `40%`, tay móc đập hụt phía sau thanh vàng và trượt mất (`FAIL 118st`; trong khi `L=2` đạt `87.5%`)."
        ),
        "fix": "Đã triển khai `latency_predispatch` (0 retrain): gửi slow call sớm hơn `L` step để plan mới về đúng giữa chunk, giữ tuổi action ≤ 7–9.",
    },
    {
        "task": "ScoopBall",
        "tag": "Vương Miện Của PhaseLock: --accel + L=4 (+72.5 pp vs LAAS)",
        "badge": "ok",
        "pair_prefix": "pair_06_ScoopBall",
        "pair_desc": "Accel(-0.07) + L=4: v31_stage2 (PASS 72st, 90.0%) vs v2 LAAS (FAIL 150st, 17.5%) @ v_c=0.30, ep=0",
        "cause": (
            "Live rollout `ep=0` cho thấy bằng chứng thị giác sắc nét nhất toàn bộ thí nghiệm (khung `40%–90%`): "
            "khi băng tải giảm tốc mạnh `0.40 → 0.14 m/s`, `v2 LAAS` vẫn nhảy mù `4..7` bước theo vận tốc vào cũ quá nhanh nên **cái vợt trắng vọt lố trước viên bi tới `+9.0 cm` (`closest_off=+9.0cm, min_dist=10.0cm`), nhấc lên cái vợt trống rỗng** còn viên bi xanh lăn ra ngoài (`FAIL 150st`). "
            "Trái lại, `FastPhaseServo` thấy bi chậm qua ảnh live và **tự ghìm pha**, **xúc gọn viên bi xanh nằm ngay trong lòng vợt** (`min_dist=5.0cm, closest_off=+3.6cm`, `PASS 72st`, cả cohort đạt **`90.0%` vs `17.5%`** với ít hơn `2.2×` slow call)!"
        ),
        "fix": "Cùng với `DoorClose` (`92.5% vs 50.0%`), `DivertPick` (`52.5% vs 0.0%`) và `HookRail` (`62.5% vs 10.0%`) ở `A4-`, đây là bằng chứng thực nghiệm sắc nét nhất cho luận điểm paper.",
    },
    {
        "task": "DoorClose",
        "tag": "Giảm Tốc + L=4: PhaseLock 92.5% vs LAAS 50.0%",
        "badge": "ok",
        "pair_prefix": "pair_07_DoorClose",
        "pair_desc": "Accel(-0.04) + L=4: v31_stage2 (PASS 64st, 92.5%) vs v2 LAAS (FAIL 157st, 50.0%) @ v_c=0.25, ep=5",
        "cause": (
            "Đóng cánh cửa tủ gắn bản lề trên băng tải giảm tốc `0.32 → 0.15 m/s` (`0.25a-0.04`, `L=4`). "
            "Trên strip live rollout `ep=5` (`robocasa 55`), kịch bản overshoot lặp lại y hệt `ScoopBall`: `v2 LAAS` nhảy theo token vận tốc đầu cao nên **vung cả cánh tay vọt lố sang trái `+13.1 cm` (`closest_step=23`, `min_dist=16.7cm`) từ rất sớm**, bỏ lại cánh cửa xanh vẫn mở toang `~90°` trôi khỏi băng (`FAIL 157st`). "
            "Trong khi đó `FastPhaseServo` ghìm pha kịp thời ở bước 52 (`min_dist=13.3cm`), gạt khít cửa vào tủ hoàn chỉnh (`PASS 64st`, cohort **`92.5%` vs `50.0%`**)."
        ),
        "fix": "Khẳng định `PhaseLock` không chỉ thắng ở tốc độ đồng nhất mà đặc biệt vượt trội khi băng tải giảm tốc.",
    },
    {
        "task": "FruitDrop",
        "tag": "Tăng Tốc + L=4: Tail Stall (LAAS 82.5% vs v31 42.5%)",
        "badge": "warn",
        "pair_prefix": "pair_08_FruitDrop",
        "pair_desc": "Accel(+0.07) + L=4: v2 LAAS (PASS 95st, 82.5%) vs v31_stage2 (FAIL 132st, 42.5%) @ v_c=0.30, ep=1",
        "cause": (
            "Khi băng tải tăng tốc mạnh `0.14 → 0.40 m/s` (`0.30a+0.07`) với trễ `L=4`, live rollout (khung `65%`) phơi bày rõ lỗi đuôi chunk: "
            "`v2 LAAS` bám sát tô đỏ (`contact@st64 -3.5cm`, `min_dist=4.5cm`) thả quả cam lọt gọn vào giữa tô (`PASS 95st`), còn `v31_stage2` bị kẹt pha ở đuôi chunk khi servo phải tăng tốc nhanh hơn (`delta_s > 0`) nên **buông quả cam rơi trễ `-6.8 cm` ngay sau chiếc tô xuống mặt băng tải trần (`min_dist=7.2cm`, `FAIL 132st`)**."
        ),
        "fix": "Đã cài đặt `latency_predispatch` trong `PhaseLockRuntime` để phát slow call sớm hơn `L` step, tránh chạm trần chunk khi tăng tốc.",
    },
    {
        "task": "ScanAim",
        "tag": "Đáy Bảng Thứ 2 Cùng WipeBoard (0–4.2%)",
        "badge": "bad",
        "pair_prefix": "pair_11_ScanAim",
        "pair_desc": "v2 (FAIL 135st, 4.2%) vs v31_stage2 (FAIL 135st, 2.3%) @ v=0.25, ep=0, seed=1000",
        "cause": (
            "Live rollout `ep=0` (`robocasa 109`) giải thích rõ vì sao `ScanAim` đứng bét cùng `WipeBoard` (88% `early_fail`): "
            "trong khung `40%`, cả `v2` lẫn `v31_stage2` cùng đưa đầu quét hướng vào hộp xám nhưng đều bị **giữ khoảng cách xa `~14.0–14.2 cm` và trễ sau vật `-4.0 cm` quanh bước 46–47**, sau đó **rút tay về sớm ở khung `65%`** khi chưa tích lũy đủ thời gian chiếu quét (`dwell time`). Do `n_obs_steps=1, history_buckets=0`, model không biết tiến trình dwell đã đủ hay chưa."
        ),
        "fix": "Cần `history_buckets > 0` để giữ trạng thái tiến trình dwell quét thay vì chỉ nhìn 1 frame hiện tại.",
    },
    {
        "task": "TrayToBin",
        "tag": "Rơi Sớm Do Rung Pha v31 (-11.5 pp vs v2)",
        "badge": "warn",
        "pair_prefix": "pair_12_TrayToBin",
        "pair_desc": "v2 (PASS 68st, 97.3%) vs v31_stage2 (FAIL 90st, 85.8%) @ v=0.30, ep=1, seed=1000",
        "cause": (
            "Nhấc khối đỏ từ khay trên băng tải đặt sang thùng xám bên cạnh (`v2` đạt `97.3%`, `v31_stage2` giảm còn `85.8%` với 37 `early_fail`). "
            "Trong live rollout `ep=1`, `v2` nhấc chuẩn ở bước 33 (`closest_off=+0.3cm, min_dist=2.7cm`) và thả khối đỏ lọt giữa thùng ở bước 68; còn `v31_stage2` khớp pha trễ hơn 6 bước (`closest_step=39, closest_off=-0.5cm`), đưa khối đỏ chạm và bật ra ở mép thùng (khung `65%–90%`), tay trống không ở bước 90."
        ),
        "fix": "Giảm nhiễu `delta_s` (`deadzone`) trong pha kẹp giữ vật nặng ở `L=0`.",
    },
]

TASK_DESCS = {
    "SideInsert": "Đút thanh vào rãnh bên khối đang chạy",
    "ShoeMat": "Đặt giày phẳng đế lên thảm trên băng tải",
    "SelectorSet": "Gạt con trượt vào đúng rãnh mục tiêu",
    "PinRelease": "Rút chốt giữ không làm nhấc khay",
    "FlipLid": "Lật mở nắp hộp trên băng tải",
    "WipeBoard": "Lau sạch vết bẩn rồi nhấc tay không ép quá lực",
    "GapThread": "Thả vật vào khe hộp không chạm vách ngăn",
    "HookRail": "Móc vật lên thanh ray trên băng tải",
    "ScoopBall": "Xúc bi lăn trên băng tải và giữ ổn định",
    "DoorClose": "Đẩy đóng cửa tủ đang trượt trên băng tải",
    "FruitDrop": "Nhặt trái cây thả vào tô đang di chuyển",
    "ScanAim": "Chiếu giữ đầu quét đúng vùng mục tiêu trên khối đang chạy",
    "TrayToBin": "Nhấc khay từ băng tải đưa sang thùng đích",
}

SHOWCASE_TASK_NAMES = [item["task"] for item in SHOWCASE_TASKS]


def parse_eval_dir(d: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate per-task and per-speed metrics from SWEEP-Bench cell log files."""
    by_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "ok": 0,
            "ep": 0,
            "early_fail": 0,
            "timeout": 0,
            "steps_ok": [],
            "steps_fail": [],
            "by_speed": defaultdict(lambda: [0, 0]),
        }
    )
    by_speed: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    infers: list[float] = []
    if not d.exists():
        return {}, {"ok": 0, "ep": 0, "cells": 0, "early_fail": 0, "timeout": 0, "inf_per_ep": 0.0}

    cells = 0
    for p in sorted(d.glob("*.log")):
        if p.name == "server.log" or p.name.startswith("worker_"):
            continue
        txt = p.read_text(errors="ignore")
        if "exec=" not in txt:
            continue
        cells += 1
        task, spd = p.stem.rsplit("_", 1)
        m = re.search(r"inferences/ep:\s*([0-9.]+)", txt)
        if m:
            infers.append(float(m.group(1)))
        st = by_task[task]
        for line in txt.splitlines():
            if not line.startswith("episode: "):
                continue
            ep = json.loads(line[9:])
            st["ep"] += 1
            by_speed[spd][1] += 1
            st["by_speed"][spd][1] += 1
            if ep["success"]:
                st["ok"] += 1
                by_speed[spd][0] += 1
                st["by_speed"][spd][0] += 1
                st["steps_ok"].append(int(ep["steps"]))
            else:
                st["steps_fail"].append(int(ep["steps"]))
                if ep.get("early_fail_step") is not None:
                    st["early_fail"] += 1
                elif int(ep["steps"]) >= 295:
                    st["timeout"] += 1

    task_out: dict[str, Any] = {}
    for t, st in sorted(by_task.items()):
        ok, ep = st["ok"], st["ep"]
        task_out[t] = {
            "ok": ok,
            "ep": ep,
            "pct": round(100.0 * ok / ep, 2) if ep else 0.0,
            "early_fail": st["early_fail"],
            "timeout": st["timeout"],
            "avg_steps_ok": round(float(np.mean(st["steps_ok"])), 1) if st["steps_ok"] else 0.0,
            "avg_steps_fail": round(float(np.mean(st["steps_fail"])), 1) if st["steps_fail"] else 0.0,
            "by_speed": {k: [v[0], v[1]] for k, v in st["by_speed"].items()},
        }
    tot_ok = sum(v["ok"] for v in task_out.values())
    tot_ep = sum(v["ep"] for v in task_out.values())
    tot_ef = sum(v["early_fail"] for v in task_out.values())
    tot_to = sum(v["timeout"] for v in task_out.values())
    summary = {
        "cells": cells,
        "ok": tot_ok,
        "ep": tot_ep,
        "pct": round(100.0 * tot_ok / tot_ep, 2) if tot_ep else 0.0,
        "early_fail": tot_ef,
        "timeout": tot_to,
        "inf_per_ep": round(float(np.mean(infers)), 2) if infers else 0.0,
        "by_speed": {k: [v[0], v[1], round(100.0 * v[0] / v[1], 2)] for k, v in sorted(by_speed.items())},
    }
    return task_out, summary


def parse_server_telemetry(server_log: Path) -> dict[str, Any] | None:
    """Extract PhaseLockRuntime fast/slow replan statistics from a server log."""
    if not server_log.exists():
        return None
    txt = server_log.read_text(errors="ignore")
    rows = re.findall(
        r"fast=(\d+) slow=(\d+) ratio=([0-9.]+) adapt=(\d+) phase=(\d+) cap=(\d+) avg_ms=([0-9.]+)",
        txt,
    )
    if not rows:
        return None
    n = len(rows)
    fast = [int(r[0]) for r in rows]
    slow = [int(r[1]) for r in rows]
    adapt = [int(r[3]) for r in rows]
    phase = [int(r[4]) for r in rows]
    cap = [int(r[5]) for r in rows]
    ms = [float(r[6]) for r in rows]
    return {
        "episodes_logged": n,
        "avg_fast": round(sum(fast) / n, 1),
        "avg_slow": round(sum(slow) / n, 1),
        "ratio": round(sum(slow) / max(sum(fast), 1), 3),
        "avg_phase_replans": round(sum(phase) / n, 2),
        "avg_cap_replans": round(sum(cap) / n, 2),
        "cap_ep_pct": round(100.0 * sum(1 for c in cap if c > 0) / n, 1),
        "avg_adapt_replans": round(sum(adapt) / n, 2),
        "adapt_ep_pct": round(100.0 * sum(1 for a in adapt if a > 0) / n, 1),
        "avg_ms": round(sum(ms) / n, 2),
    }


def collect_all_data() -> dict[str, Any]:
    """Collect g13, subset=20 Stress Test, telemetry, and pre-dispatch summaries."""
    g13_data: dict[str, Any] = {}
    for key, label, dirname, color in G13_MODELS:
        tasks, summ = parse_eval_dir(SWEEP_OUT / dirname)
        tel = parse_server_telemetry(SWEEP_OUT / dirname / "server.log")
        g13_data[key] = {
            "label": label,
            "color": color,
            "dir": dirname,
            "summary": summ,
            "tasks": tasks,
            "telemetry": tel,
        }

    # Subset=20 L=0 baseline from g13
    s20_tasks = json.loads(SUBSETS_JSON.read_text())["20"]
    s20_shorts = [t.removeprefix("Conveyor").removesuffix("-v0") for t in s20_tasks]
    baseline_s20: dict[str, Any] = {}
    for key, label, _, color in G13_MODELS:
        per_task: dict[str, dict[str, Any]] = {}
        by_s = {s: [0, 0] for s in SPEEDS_4}
        tot_ok = tot_ep = 0
        for sh in s20_shorts:
            t_ok = t_ep = 0
            t_spd = {}
            for s in SPEEDS_4:
                o, e = g13_data[key]["tasks"][sh]["by_speed"].get(s, [0, 0])
                t_ok += o
                t_ep += e
                by_s[s][0] += o
                by_s[s][1] += e
                t_spd[s] = [o, e]
            tot_ok += t_ok
            tot_ep += t_ep
            per_task[sh] = {
                "ok": t_ok,
                "ep": t_ep,
                "pct": round(100.0 * t_ok / max(t_ep, 1), 2),
                "by_speed": t_spd,
            }
        baseline_s20[key] = {
            "label": f"{label} (L=0)",
            "color": color,
            "summary": {
                "cells": len(s20_shorts) * 4,
                "ok": tot_ok,
                "ep": tot_ep,
                "pct": round(100.0 * tot_ok / max(tot_ep, 1), 2),
                "by_speed": {s: [v[0], v[1], round(100.0 * v[0] / max(v[1], 1), 2)] for s, v in by_s.items()},
            },
            "tasks": per_task,
        }

    stress_data: dict[str, Any] = {}
    for key, label, dirname, group, color in STRESS_ARMS:
        tasks, summ = parse_eval_dir(STRESS_OUT / dirname)
        tel = parse_server_telemetry(STRESS_OUT / dirname / "server.log")
        if tel and tel["avg_slow"]:
            summ["slow_calls_per_ep"] = tel["avg_slow"]
        else:
            summ["slow_calls_per_ep"] = summ["inf_per_ep"]
        stress_data[key] = {
            "label": label,
            "group": group,
            "color": color,
            "dir": dirname,
            "summary": summ,
            "tasks": tasks,
            "telemetry": tel,
        }

    # Auto-detect pre-dispatch ablation dirs if completed
    predisp_arms = []
    for dirname in [
        "eval_v31s2_lat4_predisp_m2_sub20",
        "eval_v31s2_lat4_predisp_m0_sub20",
        "eval_v31s2_accel_lat4_predisp_m2_sub20",
        "eval_v31s2_accel_lat4_predisp_m0_sub20",
    ]:
        ed = STRESS_OUT / dirname
        if ed.exists():
            tasks, summ = parse_eval_dir(ed)
            if summ["cells"] > 0:
                tel = parse_server_telemetry(ed / "server.log")
                predisp_arms.append({"dir": dirname, "summary": summ, "tasks": tasks, "telemetry": tel})

    telemetry_list = [
        ("g13 L=0 (v31_stage2)", g13_data["v31s2"]["telemetry"]),
        ("g13 L=0 (v31_phaselock)", g13_data["v31pl"]["telemetry"]),
        ("Stress L=2 (v31_stage2)", stress_data["v31s2_lat2"]["telemetry"]),
        ("Stress L=4 (v31_stage2)", stress_data["v31s2_lat4"]["telemetry"]),
        ("Stress Accel L=0 (v31_stage2)", stress_data["v31s2_accel"]["telemetry"]),
        ("Stress Accel+L=4 (v31_stage2)", stress_data["v31s2_accel_lat4"]["telemetry"]),
    ]

    all_tasks = sorted(g13_data["v2"]["tasks"].keys())
    return {
        "g13": g13_data,
        "all_tasks": all_tasks,
        "s20_tasks": s20_shorts,
        "baseline_s20": baseline_s20,
        "stress": stress_data,
        "predispatch": predisp_arms,
        "telemetry": [(name, t) for name, t in telemetry_list if t is not None],
    }


def _safe_drawtext(s: str) -> str:
    """Strip characters that break ffmpeg drawtext filter parsing."""
    return re.sub(r"[':\\\\%]", "", s)


def _encode_dual_view_job(
    short: str,
    meta: dict[str, Any],
    ext_mp4: Path,
    wr_mp4: Path,
    out_mp4: Path,
    poster_jpg: Path,
    strip_png: Path | None,
    need_video: bool,
    need_strip: bool,
) -> None:
    dur = max(min(meta["ext_t1"] - meta["ext_t0"], meta["wr_t1"] - meta["wr_t0"]), 0.5)
    if need_video:
        txt = _safe_drawtext(f"{short} | v={meta['speed']:.2f} m/s | Exterior (Left) + Wrist (Right)")
        fc = (
            "[0:v]scale=320:320:flags=lanczos[e];"
            "[1:v]scale=320:320:flags=lanczos[w];"
            f"[e][w]hstack=inputs=2:shortest=1,pad=640:352:0:32:color=0x0f172a,"
            f"drawtext=fontfile={FONT_PATH}:text='{txt}':fontcolor=white:fontsize=14:x=10:y=9[out]"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-ss",
                f"{meta['ext_t0']:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(ext_mp4),
                "-ss",
                f"{meta['wr_t0']:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(wr_mp4),
                "-filter_complex",
                fc,
                "-map",
                "[out]",
                "-threads",
                "1",
                "-c:v",
                "libx264",
                "-crf",
                "25",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
        ts_poster = max(0.0, dur * 0.45)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-ss",
                f"{ts_poster:.3f}",
                "-i",
                str(out_mp4),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(poster_jpg),
            ],
            check=True,
        )

    if need_strip and strip_png is not None:
        tmp_frames: list[Path] = []
        try:
            for fi, frac in enumerate((0.12, 0.38, 0.65, 0.90)):
                fp = FRAMES_DIR / f".tmp_{short}_{fi}.png"
                tmp_frames.append(fp)
                ts = max(0.0, dur * frac)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-threads",
                        "1",
                        "-ss",
                        f"{ts:.3f}",
                        "-i",
                        str(out_mp4),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=320:-2",
                        str(fp),
                    ],
                    check=True,
                )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-threads",
                    "1",
                    "-i",
                    str(tmp_frames[0]),
                    "-i",
                    str(tmp_frames[1]),
                    "-i",
                    str(tmp_frames[2]),
                    "-i",
                    str(tmp_frames[3]),
                    "-filter_complex",
                    "hstack=inputs=4",
                    str(strip_png),
                ],
                check=True,
            )
        finally:
            for fp in tmp_frames:
                fp.unlink(missing_ok=True)


def _encode_speedcmp_job(
    short: str,
    slow_meta: dict[str, Any],
    fast_meta: dict[str, Any],
    slow_mp4: Path,
    fast_mp4: Path,
    out_mp4: Path,
    poster_jpg: Path,
) -> None:
    s_dur = max(slow_meta["ext_t1"] - slow_meta["ext_t0"], 0.5)
    f_dur = max(fast_meta["ext_t1"] - fast_meta["ext_t0"], 0.5)
    max_dur = max(s_dur, f_dur)
    pad_s = max(0.0, f_dur - s_dur)
    pad_f = max(0.0, s_dur - f_dur)

    s_txt = _safe_drawtext(f"SLOW v={slow_meta['speed']:.2f} m/s ({slow_meta['length']} steps)")
    f_txt = _safe_drawtext(f"FAST v={fast_meta['speed']:.2f} m/s ({fast_meta['length']} steps)")

    s_chain = "[0:v]scale=320:320:flags=lanczos"
    if pad_s > 0.01:
        s_chain += f",tpad=stop_mode=clone:stop_duration={pad_s:.3f}"
    s_chain += "[s]"

    f_chain = "[1:v]scale=320:320:flags=lanczos"
    if pad_f > 0.01:
        f_chain += f",tpad=stop_mode=clone:stop_duration={pad_f:.3f}"
    f_chain += "[f]"

    fc = (
        f"{s_chain};{f_chain};"
        "[s][f]hstack=inputs=2:shortest=0,pad=640:352:0:32:color=0x0f172a,"
        f"drawtext=fontfile={FONT_PATH}:text='{s_txt}':fontcolor=0x86efac:fontsize=13:x=10:y=10,"
        f"drawtext=fontfile={FONT_PATH}:text='{f_txt}':fontcolor=0xfca5a5:fontsize=13:x=330:y=10[out]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{slow_meta['ext_t0']:.3f}",
            "-t",
            f"{s_dur:.3f}",
            "-i",
            str(slow_mp4),
            "-ss",
            f"{fast_meta['ext_t0']:.3f}",
            "-t",
            f"{f_dur:.3f}",
            "-i",
            str(fast_mp4),
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            "-t",
            f"{max_dur:.3f}",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-crf",
            "25",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    ts_poster = max(0.0, min(s_dur, f_dur) * 0.45)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{ts_poster:.3f}",
            "-i",
            str(out_mp4),
            "-frames:v",
            "1",
            "-q:v",
            "4",
            str(poster_jpg),
        ],
        check=True,
    )


def extract_expert_videos(all_tasks: list[str], force: bool = False) -> dict[str, dict[str, Any]]:
    """Extract H.264 dual-view (Exterior+Wrist) clips for all 80 tasks + Slow-vs-Fast comparisons."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    POSTERS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    for stale in list(VIDEOS_DIR.glob(".tmp_*")) + list(FRAMES_DIR.glob(".tmp_*")):
        stale.unlink(missing_ok=True)

    videos_info: dict[str, dict[str, Any]] = {}
    if not RANGES_JSON.exists() or not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Missing dataset/ranges: {RANGES_JSON} or {DATASET_ROOT}")

    ranges = json.loads(RANGES_JSON.read_text())
    ranges_by_short: dict[str, tuple[int, int]] = {}
    for r in ranges:
        short = r["gym_id"].removeprefix("Conveyor").removesuffix("-v0")
        ranges_by_short[short] = (int(r["episodes"][0]), int(r["episodes"][1]))

    missing_ranges = sorted(set(all_tasks) - set(ranges_by_short))
    if missing_ranges:
        raise KeyError(f"Tasks missing from ranges.json: {missing_ranges}")

    ep_meta: dict[int, dict[str, Any]] = {}
    for pq_path in sorted((DATASET_ROOT / "meta/episodes").glob("**/*.parquet")):
        tbl = pq.read_table(
            pq_path,
            columns=[
                "episode_index",
                "length",
                "tasks",
                "stats/belt_speed/mean",
                "videos/observation.images.exterior/chunk_index",
                "videos/observation.images.exterior/file_index",
                "videos/observation.images.exterior/from_timestamp",
                "videos/observation.images.exterior/to_timestamp",
                "videos/observation.images.wrist/chunk_index",
                "videos/observation.images.wrist/file_index",
                "videos/observation.images.wrist/from_timestamp",
                "videos/observation.images.wrist/to_timestamp",
            ],
        )
        for i in range(tbl.num_rows):
            ep_idx = int(tbl["episode_index"][i].as_py())
            sval = tbl["stats/belt_speed/mean"][i].as_py()
            if isinstance(sval, (list, tuple)):
                speed = float(sval[0]) if sval else 0.0
            else:
                speed = float(sval) if sval is not None else 0.0
            pval = tbl["tasks"][i].as_py()
            prompt = (str(pval[0]) if pval else "") if isinstance(pval, (list, tuple)) else str(pval or "")
            ep_meta[ep_idx] = {
                "length": int(tbl["length"][i].as_py()),
                "speed": speed,
                "prompt": prompt,
                "ext_chunk": int(tbl["videos/observation.images.exterior/chunk_index"][i].as_py()),
                "ext_file": int(tbl["videos/observation.images.exterior/file_index"][i].as_py()),
                "ext_t0": float(tbl["videos/observation.images.exterior/from_timestamp"][i].as_py()),
                "ext_t1": float(tbl["videos/observation.images.exterior/to_timestamp"][i].as_py()),
                "wr_chunk": int(tbl["videos/observation.images.wrist/chunk_index"][i].as_py()),
                "wr_file": int(tbl["videos/observation.images.wrist/file_index"][i].as_py()),
                "wr_t0": float(tbl["videos/observation.images.wrist/from_timestamp"][i].as_py()),
                "wr_t1": float(tbl["videos/observation.images.wrist/to_timestamp"][i].as_py()),
            }

    showcase_set = set(SHOWCASE_TASK_NAMES)
    futures = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for short in all_tasks:
            s0, s1 = ranges_by_short[short]
            avail = [idx for idx in range(s0, s1 + 1) if idx in ep_meta]
            if not avail:
                raise ValueError(f"No parquet metadata for task {short} in range [{s0}, {s1}]")

            cands = [
                i for i in avail if 0.22 <= ep_meta[i]["speed"] <= 0.34 and 45 <= ep_meta[i]["length"] <= 140
            ]
            if cands:
                cands.sort(key=lambda i: abs(ep_meta[i]["speed"] - 0.28))
                pick = cands[len(cands) // 2]
            else:
                cands2 = [i for i in avail if 45 <= ep_meta[i]["length"] <= 160]
                if cands2:
                    cands2.sort(key=lambda i: abs(ep_meta[i]["speed"] - 0.28))
                    pick = cands2[0]
                else:
                    pick = avail[0]

            m = ep_meta[pick]
            ext_mp4 = (
                DATASET_ROOT
                / f"videos/observation.images.exterior/chunk-{m['ext_chunk']:03d}/file-{m['ext_file']:03d}.mp4"
            )
            wr_mp4 = (
                DATASET_ROOT
                / f"videos/observation.images.wrist/chunk-{m['wr_chunk']:03d}/file-{m['wr_file']:03d}.mp4"
            )
            out_mp4 = VIDEOS_DIR / f"expert_{short}.mp4"
            poster_jpg = POSTERS_DIR / f"expert_{short}.jpg"
            is_showcase = short in showcase_set
            strip_png = (FRAMES_DIR / f"expert_{short}_strip.png") if is_showcase else None

            need_video = (
                force
                or (not out_mp4.is_file())
                or (out_mp4.stat().st_size == 0)
                or (not poster_jpg.is_file())
            )
            need_strip = is_showcase and (
                force or need_video or (strip_png is not None and not strip_png.is_file())
            )
            if need_video or need_strip:
                futures.append(
                    pool.submit(
                        _encode_dual_view_job,
                        short,
                        m,
                        ext_mp4,
                        wr_mp4,
                        out_mp4,
                        poster_jpg,
                        strip_png,
                        need_video,
                        need_strip,
                    )
                )

            speedcmp_mp4: Path | None = None
            speedcmp_poster: Path | None = None
            slow_speed: float | None = None
            fast_speed: float | None = None
            if is_showcase:
                slow_cands = [i for i in avail if ep_meta[i]["speed"] <= 0.16 and ep_meta[i]["length"] <= 220]
                slow_idx = min(slow_cands or avail, key=lambda i: ep_meta[i]["speed"])
                fast_cands = [i for i in avail if ep_meta[i]["speed"] >= 0.34 and ep_meta[i]["length"] <= 160]
                fast_idx = max(fast_cands or avail, key=lambda i: ep_meta[i]["speed"])

                sm = ep_meta[slow_idx]
                fm = ep_meta[fast_idx]
                slow_speed = round(sm["speed"], 3)
                fast_speed = round(fm["speed"], 3)
                slow_src = (
                    DATASET_ROOT
                    / f"videos/observation.images.exterior/chunk-{sm['ext_chunk']:03d}/file-{sm['ext_file']:03d}.mp4"
                )
                fast_src = (
                    DATASET_ROOT
                    / f"videos/observation.images.exterior/chunk-{fm['ext_chunk']:03d}/file-{fm['ext_file']:03d}.mp4"
                )
                speedcmp_mp4 = VIDEOS_DIR / f"speedcmp_{short}.mp4"
                speedcmp_poster = POSTERS_DIR / f"speedcmp_{short}.jpg"
                if (
                    force
                    or (not speedcmp_mp4.is_file())
                    or (speedcmp_mp4.stat().st_size == 0)
                    or (not speedcmp_poster.is_file())
                ):
                    futures.append(
                        pool.submit(
                            _encode_speedcmp_job,
                            short,
                            sm,
                            fm,
                            slow_src,
                            fast_src,
                            speedcmp_mp4,
                            speedcmp_poster,
                        )
                    )

            pair_matches = sorted(VIDEOS_DIR.glob(f"pair_*_{short}*.mp4"))
            pair_mp4 = pair_matches[0] if pair_matches else None
            pair_poster = (POSTERS_DIR / f"{pair_mp4.stem}.jpg") if pair_mp4 else None
            pair_strip = (FRAMES_DIR / f"{pair_mp4.stem}_strip.png") if pair_mp4 else None
            videos_info[short] = {
                "expert_mp4": f"videos/{out_mp4.name}",
                "expert_poster": f"videos/posters/{poster_jpg.name}",
                "expert_strip": f"videos/frames/{strip_png.name}" if strip_png is not None else None,
                "speed": round(m["speed"], 3),
                "length": m["length"],
                "prompt": m["prompt"],
                "speedcmp_mp4": f"videos/{speedcmp_mp4.name}" if speedcmp_mp4 is not None else None,
                "speedcmp_poster": f"videos/posters/{speedcmp_poster.name}"
                if speedcmp_poster is not None
                else None,
                "slow_speed": slow_speed,
                "fast_speed": fast_speed,
                "pair_mp4": f"videos/{pair_mp4.name}" if (pair_mp4 and pair_mp4.is_file()) else None,
                "pair_poster": f"videos/posters/{pair_poster.name}"
                if (pair_poster and pair_poster.is_file())
                else None,
                "pair_strip": f"videos/frames/{pair_strip.name}"
                if (pair_strip and pair_strip.is_file())
                else None,
            }

        for fut in as_completed(futures):
            fut.result()

    return videos_info


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#cbd5e1",
        }
    )


def make_plots(data: dict[str, Any]) -> None:
    """Generate the 8 publication-quality diagnostic plots into `plots/`."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _style_matplotlib()

    # 1. G13 13-Speed Curves
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    xs = [float(s) for s in SPEEDS_G13]
    ax.axvspan(0.095, 0.185, color="#ecfdf5", alpha=0.7, label="Slow band (0.10–0.175)")
    ax.axvspan(0.185, 0.3125, color="#eff6ff", alpha=0.7, label="Mid band (0.20–0.30)")
    ax.axvspan(0.3125, 0.405, color="#fef2f2", alpha=0.7, label="Fast band (0.325–0.40)")
    markers = {"e0": "o", "v2": "s", "v31s2": "^", "v31pl": "D"}
    for key, label, _, color in G13_MODELS:
        m = data["g13"][key]
        ys = [m["summary"]["by_speed"][s][2] for s in SPEEDS_G13]
        ax.plot(
            xs,
            ys,
            marker=markers[key],
            linewidth=2.3,
            markersize=6,
            color=color,
            label=f"{label}  —  Mean {m['summary']['pct']:.2f}%",
        )
        ax.annotate(
            f"{ys[-1]:.1f}%",
            (xs[-1], ys[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
    ax.set_xlim(0.095, 0.422)
    ax.set_ylim(54, 76)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [
            f"{x:.3f}" if int(round(x * 1000)) % 25 == 0 and int(round(x * 1000)) % 50 != 0 else f"{x:.2f}"
            for x in xs
        ],
        rotation=30,
        ha="right",
    )
    ax.set_xlabel("Belt Speed (m/s) — Full 80-task SWEEP-Bench Grid (g13, 1,040 cells = 20,800 eps/model)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title(
        "SWEEP-80 (13-Speed Grid): Clock-DEM v2 (70.64%) vs PhaseLock v3.1 (68.47%) vs Baseline e0 (61.82%)"
    )
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_g13_speed_curves.png")
    plt.close(fig)

    # 2. G13 Failure Taxonomy (Overall + 6 Representative Tasks)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.2), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.55]}
    )
    keys = [k for k, *_ in G13_MODELS]
    labels = ["e0\nBaseline", "v2\nClock-DEM", "v31_stage2\n(Frozen Slow)", "v31_phaselock\n(E2E Joint)"]
    succ_p = [100.0 * data["g13"][k]["summary"]["ok"] / data["g13"][k]["summary"]["ep"] for k in keys]
    ef_p = [100.0 * data["g13"][k]["summary"]["early_fail"] / data["g13"][k]["summary"]["ep"] for k in keys]
    to_p = [100.0 * data["g13"][k]["summary"]["timeout"] / data["g13"][k]["summary"]["ep"] for k in keys]
    x = np.arange(len(keys))
    ax1.bar(x, succ_p, width=0.58, color="#10b981", label="Success")
    ax1.bar(x, ef_p, width=0.58, bottom=succ_p, color="#ef4444", label="Early-Fail (Belt Exit / Latch Trip)")
    ax1.bar(
        x,
        to_p,
        width=0.58,
        bottom=np.array(succ_p) + np.array(ef_p),
        color="#f59e0b",
        label="Timeout (Stuck >=295 steps)",
    )
    for i in range(len(keys)):
        ax1.text(
            i,
            succ_p[i] / 2,
            f"{succ_p[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9.5,
        )
        ax1.text(
            i,
            succ_p[i] + ef_p[i] / 2,
            f"{ef_p[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
        ax1.text(
            i,
            succ_p[i] + ef_p[i] + to_p[i] / 2,
            f"{to_p[i]:.1f}%",
            ha="center",
            va="center",
            color="#111827",
            fontweight="bold",
            fontsize=8,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Share of 20,800 Episodes (%)")
    ax1.set_title("Overall g13 Failure Taxonomy")
    ax1.legend(loc="upper right", fontsize=8)

    diag_tasks = ["SideInsert", "FlipLid", "PinRelease", "SelectorSet", "SpringHold", "WipeBoard"]
    x2 = np.arange(len(diag_tasks))
    w = 0.20
    for j, (key, short_lbl, _, color) in enumerate(
        [
            ("e0", "e0", "", "#64748b"),
            ("v2", "v2", "", "#2563eb"),
            ("v31s2", "v31_stage2", "", "#059669"),
            ("v31pl", "v31_phaselock", "", "#d97706"),
        ]
    ):
        ys = [data["g13"][key]["tasks"][t]["pct"] for t in diag_tasks]
        bars = ax2.bar(x2 + (j - 1.5) * w, ys, width=w, color=color, label=short_lbl)
        for b, val in zip(bars, ys, strict=True):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                val + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1e293b",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(diag_tasks, rotation=15, ha="right")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("6 High-Diagnostic Tasks Across Models (L=0)")
    ax2.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_g13_failure_taxonomy.png")
    plt.close(fig)

    # 3. G13 Top Task Deltas (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), dpi=180)
    tasks_all = data["all_tasks"]
    v2_t = data["g13"]["v2"]["tasks"]
    e0_t = data["g13"]["e0"]["tasks"]
    s2_t = data["g13"]["v31s2"]["tasks"]
    pl_t = data["g13"]["v31pl"]["tasks"]

    # Panel A: Top 12 v2 - e0
    diffs_v2_e0 = sorted(
        [(t, v2_t[t]["pct"] - e0_t[t]["pct"]) for t in tasks_all], key=lambda r: r[1], reverse=True
    )
    pick_a = diffs_v2_e0[:10] + diffs_v2_e0[-2:]
    pick_a = pick_a[::-1]
    ya = np.arange(len(pick_a))
    va = [r[1] for r in pick_a]
    axes[0].barh(ya, va, color=["#2563eb" if v >= 0 else "#dc2626" for v in va])
    axes[0].axvline(0, color="#334155", linewidth=0.8)
    axes[0].set_yticks(ya)
    axes[0].set_yticklabels([r[0] for r in pick_a], fontsize=8.5)
    axes[0].set_xlabel("Delta Success Rate (pp)")
    axes[0].set_title("Clock-DEM v2 vs e0\n(+8.82 pp Overall)")
    for idx_y, val in enumerate(va):
        axes[0].text(
            val + (1.2 if val >= 0 else -1.2),
            idx_y,
            f"{val:+.1f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=7.5,
        )
    axes[0].set_xlim(-18, 92)

    # Panel B: v31s2 - v2 top 7 drops + top 6 wins
    diffs_s2_v2 = sorted([(t, s2_t[t]["pct"] - v2_t[t]["pct"]) for t in tasks_all], key=lambda r: r[1])
    pick_b = diffs_s2_v2[:7] + diffs_s2_v2[-6:]
    yb = np.arange(len(pick_b))
    vb = [r[1] for r in pick_b]
    axes[1].barh(yb, vb, color=["#059669" if v >= 0 else "#dc2626" for v in vb])
    axes[1].axvline(0, color="#334155", linewidth=0.8)
    axes[1].set_yticks(yb)
    axes[1].set_yticklabels([r[0] for r in pick_b], fontsize=8.5)
    axes[1].set_xlabel("Delta Success Rate (pp)")
    axes[1].set_title("v31_stage2 vs v2 (L=0)\n(-2.17 pp Overall)")
    for idx_y, val in enumerate(vb):
        axes[1].text(
            val + (0.6 if val >= 0 else -0.6),
            idx_y,
            f"{val:+.1f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=7.5,
        )
    axes[1].set_xlim(-30, 15)

    # Panel C: v31pl - v2 top 7 drops + top 6 wins
    diffs_pl_v2 = sorted([(t, pl_t[t]["pct"] - v2_t[t]["pct"]) for t in tasks_all], key=lambda r: r[1])
    pick_c = diffs_pl_v2[:7] + diffs_pl_v2[-6:]
    yc = np.arange(len(pick_c))
    vc = [r[1] for r in pick_c]
    axes[2].barh(yc, vc, color=["#d97706" if v >= 0 else "#dc2626" for v in vc])
    axes[2].axvline(0, color="#334155", linewidth=0.8)
    axes[2].set_yticks(yc)
    axes[2].set_yticklabels([r[0] for r in pick_c], fontsize=8.5)
    axes[2].set_xlabel("Delta Success Rate (pp)")
    axes[2].set_title("v31_phaselock (E2E) vs v2 (L=0)\n(-3.77 pp Overall)")
    for idx_y, val in enumerate(vc):
        axes[2].text(
            val + (1.2 if val >= 0 else -1.2),
            idx_y,
            f"{val:+.1f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=7.5,
        )
    axes[2].set_xlim(-66, 26)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_g13_top_task_deltas.png")
    plt.close(fig)

    # 4. Full 80-Task Heatmap (2 side-by-side 40-task blocks)
    sorted_tasks = sorted(tasks_all, key=lambda t: v2_t[t]["pct"], reverse=True)
    mat = np.array([[data["g13"][k]["tasks"][t]["pct"] for k, *_ in G13_MODELS] for t in sorted_tasks])
    fig, (h1, h2) = plt.subplots(1, 2, figsize=(13.5, 11.5), dpi=180)
    col_names = ["e0", "v2", "v31_s2", "v31_pl"]
    for ax, sl, title in [
        (h1, slice(0, 40), "Tasks #1–#40 (Sorted by v2)"),
        (h2, slice(40, 80), "Tasks #41–#80 (Harder Tail)"),
    ]:
        sub = mat[sl]
        im = ax.imshow(sub, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(col_names, fontweight="bold", fontsize=9.5)
        ax.set_yticks(np.arange(sub.shape[0]))
        ax.set_yticklabels(sorted_tasks[sl], fontsize=7.8)
        ax.set_title(title)
        ax.grid(False)
        for i in range(sub.shape[0]):
            for j in range(4):
                v = sub[i, j]
                txt_c = "white" if (v < 24 or v > 82) else "#111827"
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.8, color=txt_c)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.10, wspace=0.25)
    cax = fig.add_axes([0.24, 0.04, 0.52, 0.016])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("g13 Mean Success Rate (%) across 260 episodes/task")
    fig.suptitle(
        "Full 80-Task SWEEP-Bench Performance Atlas (e0 vs v2 vs v31_stage2 vs v31_phaselock)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(PLOTS_DIR / "04_g13_80task_heatmap.png")
    plt.close(fig)

    # 5. Stress Test Latency Degradation & Compute-Accuracy Pareto
    fig, (p1, p2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    lat_xs = [0, 2, 4]
    # Note v2 async/conc/laas equal v2 sync (65.94%) at L=0; v31s2 equals 62.88% at L=0
    s20_v2 = data["baseline_s20"]["v2"]["summary"]["pct"]
    s20_v31 = data["baseline_s20"]["v31s2"]["summary"]["pct"]
    curves = [
        (
            "v31_stage2 PhaseLock (15.5–15.9 slow/ep)",
            [
                s20_v31,
                data["stress"]["v31s2_lat2"]["summary"]["pct"],
                data["stress"]["v31s2_lat4"]["summary"]["pct"],
            ],
            "#059669",
            "^",
            "-",
        ),
        (
            "v2 LAAS N=16 (32.8–63.2 slow/ep)",
            [
                s20_v2,
                data["stress"]["v2_laas_lat2"]["summary"]["pct"],
                data["stress"]["v2_laas_lat4"]["summary"]["pct"],
            ],
            "#2563eb",
            "s",
            "-",
        ),
        (
            "v2 async N=8 (14.3–16.4 slow/ep)",
            [
                s20_v2,
                data["stress"]["v2_async_lat2"]["summary"]["pct"],
                data["stress"]["v2_async_lat4"]["summary"]["pct"],
            ],
            "#ef4444",
            "o",
            "--",
        ),
        (
            "v2 concurrent N=8 (42.2–81.9 slow/ep)",
            [
                s20_v2,
                data["stress"]["v2_conc_lat2"]["summary"]["pct"],
                data["stress"]["v2_conc_lat4"]["summary"]["pct"],
            ],
            "#f97316",
            "x",
            ":",
        ),
    ]
    for idx_c, (lbl, ys, c, mk, ls) in enumerate(curves):
        p1.plot(lat_xs, ys, marker=mk, linestyle=ls, linewidth=2.4, markersize=7, color=c, label=lbl)
        for lx, ly in zip(lat_xs, ys, strict=True):
            if lx == 0 and idx_c not in (0, 1):
                continue
            dy = -4.2 if (lx == 0 and idx_c == 0) else (2.0 if c != "#f97316" else -3.8)
            p1.text(lx, ly + dy, f"{ly:.1f}%", ha="center", fontsize=8, color=c, fontweight="bold")
    p1.set_xticks(lat_xs)
    p1.set_xticklabels(["L=0 (0 ms)", "L=2 (100 ms)", "L=4 (200 ms)"])
    p1.set_xlim(-0.3, 4.4)
    p1.set_ylim(-3, 74)
    p1.set_ylabel("Success Rate on subset=20 (%)")
    p1.set_title("Constant-Speed Inference Latency Degradation")
    p1.legend(bbox_to_anchor=(0.98, 0.16), loc="lower right", fontsize=7.6)

    # Panel 2: Compute vs Success Pareto across L=2, L=4, Accel+L=4
    pts = [
        (
            "v31 L=2",
            data["stress"]["v31s2_lat2"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v31s2_lat2"]["summary"]["pct"],
            "#059669",
            "^",
        ),
        (
            "v2 async L=2",
            data["stress"]["v2_async_lat2"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v2_async_lat2"]["summary"]["pct"],
            "#ef4444",
            "o",
        ),
        (
            "v2 LAAS L=2",
            data["stress"]["v2_laas_lat2"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v2_laas_lat2"]["summary"]["pct"],
            "#2563eb",
            "s",
        ),
        (
            "v31 L=4",
            data["stress"]["v31s2_lat4"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v31s2_lat4"]["summary"]["pct"],
            "#059669",
            "^",
        ),
        (
            "v2 async L=4",
            data["stress"]["v2_async_lat4"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v2_async_lat4"]["summary"]["pct"],
            "#ef4444",
            "o",
        ),
        (
            "v2 LAAS L=4",
            data["stress"]["v2_laas_lat4"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v2_laas_lat4"]["summary"]["pct"],
            "#2563eb",
            "s",
        ),
        (
            "v31 Accel+L4",
            data["stress"]["v31s2_accel_lat4"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v31s2_accel_lat4"]["summary"]["pct"],
            "#047857",
            "D",
        ),
        (
            "v2 LAAS Accel+L4",
            data["stress"]["v2_laas_accel_lat4"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v2_laas_accel_lat4"]["summary"]["pct"],
            "#1d4ed8",
            "D",
        ),
        (
            "v2 async Accel+L4",
            data["stress"]["v2_async_accel_lat4"]["summary"]["slow_calls_per_ep"],
            data["stress"]["v2_async_accel_lat4"]["summary"]["pct"],
            "#b91c1c",
            "D",
        ),
    ]
    # Connect same-regime pairs cleanly
    p2.plot(
        [pts[0][1], pts[2][1]],
        [pts[0][2], pts[2][2]],
        color="#94a3b8",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
    )
    p2.plot(
        [pts[3][1], pts[5][1]],
        [pts[3][2], pts[5][2]],
        color="#94a3b8",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
    )
    p2.plot(
        [pts[6][1], pts[7][1]],
        [pts[6][2], pts[7][2]],
        color="#059669",
        linestyle="-",
        linewidth=1.6,
        zorder=1,
        label="Accel+L=4 Pareto Front",
    )
    for lbl, cx, cy, col, mk in pts:
        p2.scatter([cx], [cy], s=95, color=col, marker=mk, zorder=3, edgecolors="#0f172a", linewidths=0.7)
        ox_t, oy_t = (5, 4) if "LAAS" not in lbl else (-6, 6)
        if lbl == "v31 Accel+L4":
            ox_t, oy_t = (-4, 8)
        elif lbl == "v2 async Accel+L4":
            ox_t, oy_t = (-16, 12)
        elif lbl == "v2 async L=4":
            ox_t, oy_t = (8, -5)
        p2.annotate(
            f"{lbl}\n({cy:.1f}%)",
            (cx, cy),
            xytext=(ox_t, oy_t),
            textcoords="offset points",
            fontsize=7.6,
            color="#0f172a",
        )
    p2.set_xlabel("Slow Planner Calls / Episode (Compute Cost)")
    p2.set_ylabel("Success Rate (%)")
    p2.set_xlim(5, 72)
    p2.set_ylim(-4, 75)
    p2.set_title("Compute-vs-Accuracy Pareto (Upper-Left = Better)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_stress_latency_pareto.png")
    plt.close(fig)

    # 6. Acceleration + Latency Asymmetry
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    ax_x = np.arange(len(ACCEL_ALL))
    aw = 0.16
    accel_series = [
        ("v31s2 Accel (L=0)", "v31s2_accel", "#86efac"),
        ("v2 Accel (L=0)", "v2_accel", "#93c5fd"),
        ("v31s2 Accel+L=4", "v31s2_accel_lat4", "#059669"),
        ("v2 LAAS Accel+L=4", "v2_laas_accel_lat4", "#2563eb"),
        ("v2 async Accel+L=4", "v2_async_accel_lat4", "#ef4444"),
    ]
    for j, (lbl, k, col) in enumerate(accel_series):
        ys = [data["stress"][k]["summary"]["by_speed"][s][2] for s in ACCEL_ALL]
        bars = a1.bar(
            ax_x + (j - 2) * aw, ys, width=aw, color=col, edgecolor="#334155", linewidth=0.4, label=lbl
        )
        if k in ("v31s2_accel_lat4", "v2_laas_accel_lat4"):
            for b, v in zip(bars, ys, strict=True):
                a1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.0,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )
    a1.set_xticks(ax_x)
    a1.set_xticklabels(
        [
            "0.25 a=+0.04\n(Accelerate)",
            "0.25 a=-0.04\n(Decelerate)",
            "0.30 a=+0.07\n(Strong Accel)",
            "0.30 a=-0.07\n(Strong Decel)",
        ]
    )
    a1.set_ylim(0, 58)
    a1.set_ylabel("Success Rate (%)")
    a1.set_title("Belt Acceleration Stress Test (L=0 & L=4): PhaseLock Wins Deceleration")
    a1.legend(loc="upper right", fontsize=7.8)

    # Panel 2: Per-task delta (v31s2 - v2 LAAS) on Decel+L4 vs Accel+L4
    t_neg = data["stress"]["v31s2_accel_lat4"]["tasks"]
    l_neg = data["stress"]["v2_laas_accel_lat4"]["tasks"]
    deltas_neg = []
    for t in data["s20_tasks"]:
        v3_n = (
            100.0
            * sum(t_neg[t]["by_speed"][s][0] for s in ACCEL_NEG)
            / max(sum(t_neg[t]["by_speed"][s][1] for s in ACCEL_NEG), 1)
        )
        la_n = (
            100.0
            * sum(l_neg[t]["by_speed"][s][0] for s in ACCEL_NEG)
            / max(sum(l_neg[t]["by_speed"][s][1] for s in ACCEL_NEG), 1)
        )
        v3_p = (
            100.0
            * sum(t_neg[t]["by_speed"][s][0] for s in ACCEL_POS)
            / max(sum(t_neg[t]["by_speed"][s][1] for s in ACCEL_POS), 1)
        )
        la_p = (
            100.0
            * sum(l_neg[t]["by_speed"][s][0] for s in ACCEL_POS)
            / max(sum(l_neg[t]["by_speed"][s][1] for s in ACCEL_POS), 1)
        )
        deltas_neg.append((t, v3_n - la_n, v3_p - la_p))
    deltas_neg.sort(key=lambda r: r[1])
    y_d = np.arange(len(deltas_neg))
    a2.barh(
        y_d + 0.18,
        [r[1] for r in deltas_neg],
        height=0.35,
        color="#059669",
        label="Deceleration (A4- : v31 - LAAS)",
    )
    a2.barh(
        y_d - 0.18,
        [r[2] for r in deltas_neg],
        height=0.35,
        color="#f59e0b",
        label="Acceleration (A4+ : v31 - LAAS)",
    )
    a2.axvline(0, color="#0f172a", linewidth=0.9)
    a2.set_yticks(y_d)
    a2.set_yticklabels([r[0] for r in deltas_neg], fontsize=8.0)
    a2.set_xlabel("Per-Task Delta vs v2 LAAS (pp)")
    a2.set_title("Asymmetry Explained: Deceleration Wins vs Accel Tail Drops")
    a2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_stress_accel_asymmetry.png")
    plt.close(fig)

    # 7. Stress Test 20-Task Complete Matrix Heatmap
    cols = [
        ("L2\nv31", "v31s2_lat2", None),
        ("L2\nasy", "v2_async_lat2", None),
        ("L2\nLAAS", "v2_laas_lat2", None),
        ("L4\nv31", "v31s2_lat4", None),
        ("L4\nasy", "v2_async_lat4", None),
        ("L4\nLAAS", "v2_laas_lat4", None),
        ("Acc\nv31", "v31s2_accel", None),
        ("Acc\nv2", "v2_accel", None),
        ("A4-\nv31", "v31s2_accel_lat4", ACCEL_NEG),
        ("A4-\nLAAS", "v2_laas_accel_lat4", ACCEL_NEG),
        ("A4+\nv31", "v31s2_accel_lat4", ACCEL_POS),
        ("A4+\nLAAS", "v2_laas_accel_lat4", ACCEL_POS),
    ]
    mat_s = np.zeros((len(data["s20_tasks"]), len(cols)))
    for i, t in enumerate(data["s20_tasks"]):
        for j, (_, ak, spds) in enumerate(cols):
            td = data["stress"][ak]["tasks"][t]
            if spds is None:
                mat_s[i, j] = td["pct"]
            else:
                ok = sum(td["by_speed"][s][0] for s in spds)
                ep = sum(td["by_speed"][s][1] for s in spds)
                mat_s[i, j] = 100.0 * ok / max(ep, 1)
    fig, ax = plt.subplots(figsize=(13.0, 8.2), dpi=180)
    im = ax.imshow(mat_s, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=8.8, fontweight="bold")
    ax.set_yticks(np.arange(len(data["s20_tasks"])))
    ax.set_yticklabels(data["s20_tasks"], fontsize=8.8)
    for sep in (2.5, 5.5, 7.5, 9.5):
        ax.axvline(sep, color="#0f172a", linewidth=1.6)
    ax.grid(False)
    for i in range(mat_s.shape[0]):
        for j in range(mat_s.shape[1]):
            v = mat_s[i, j]
            tc = "white" if (v < 24 or v > 82) else "#111827"
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.6, color=tc)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Success Rate (%)")
    ax.set_title("Complete 20-Task Stress Test Heatmap (L=2, L=4, Accel, Decel+L=4, Accel+L=4)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "07_stress_20task_matrix.png")
    plt.close(fig)

    # 8. PhaseLockRuntime Diagnostic Telemetry
    tel = data["telemetry"]
    if tel:
        fig, (t1, t2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180)
        names = [
            x[0]
            .replace("Stress ", "")
            .replace("v31_stage2", "v31_s2")
            .replace("v31_phaselock", "v31_pl")
            .replace(" (", "\n(")
            for x in tel
        ]
        tx = np.arange(len(tel))
        cap_pcts = [x[1]["cap_ep_pct"] for x in tel]
        adapt_pcts = [x[1]["adapt_ep_pct"] for x in tel]
        ratios = [100.0 * x[1]["ratio"] for x in tel]
        t1.bar(
            tx - 0.18,
            cap_pcts,
            width=0.35,
            color="#f59e0b",
            label="% Episodes hitting cap_replan (Late Stall)",
        )
        t1.bar(
            tx + 0.18,
            adapt_pcts,
            width=0.35,
            color="#dc2626",
            label="% Episodes triggering adaptive_replan (thresh=0.35)",
        )
        for i, (cp, ap) in enumerate(zip(cap_pcts, adapt_pcts, strict=True)):
            t1.text(i - 0.18, cp + 0.8, f"{cp:.1f}%", ha="center", fontsize=8, fontweight="bold")
            t1.text(i + 0.18, ap + 0.8, f"{ap:.1f}%", ha="center", fontsize=8, fontweight="bold")
        t1.set_xticks(tx)
        t1.set_xticklabels(names, fontsize=8)
        t1.set_ylim(0, 35)
        t1.set_ylabel("Fraction of Episodes (%)")
        t1.set_title("PhaseLockRuntime Trigger Diagnostics: Dormant Adaptive & Cap Stalls")
        t1.legend(loc="upper left", fontsize=8)

        avg_ms = [x[1]["avg_ms"] for x in tel]
        t2.bar(tx - 0.18, ratios, width=0.35, color="#059669", label="Slow/Fast Call Ratio (%)")
        t2.bar(tx + 0.18, avg_ms, width=0.35, color="#2563eb", label="Mean Step Time incl. Preproc (ms)")
        for i, (rt, ms_v) in enumerate(zip(ratios, avg_ms, strict=True)):
            t2.text(i - 0.18, rt + 0.5, f"{rt:.1f}%", ha="center", fontsize=8)
            t2.text(i + 0.18, ms_v + 0.5, f"{ms_v:.1f}ms", ha="center", fontsize=8)
        t2.set_xticks(tx)
        t2.set_xticklabels(names, fontsize=8)
        t2.set_ylim(0, 26)
        t2.set_ylabel("Ratio (%) / Latency (ms)")
        t2.set_title("Dual-Rate Efficiency: ~11–13% Slow Planner Duty Cycle")
        t2.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "08_phaselock_telemetry.png")
        plt.close(fig)


def render_html(data: dict[str, Any], videos: dict[str, dict[str, Any]]) -> None:
    """Render the interactive self-contained HTML forensic report."""
    g13 = data["g13"]
    stress = data["stress"]
    b20 = data["baseline_s20"]

    total_eps = sum(g13[k]["summary"]["ep"] for k, *_ in G13_MODELS) + sum(
        stress[k]["summary"]["ep"] for k, *_ in STRESS_ARMS
    )

    live_metrics_path = DATA_DIR / "live_rollout_metrics.json"
    live_pairs = (
        json.loads(live_metrics_path.read_text()).get("pairs", {}) if live_metrics_path.is_file() else {}
    )

    def _fmt_live_side(s: dict[str, Any]) -> str:
        res = "PASS" if s.get("success") else "FAIL"
        st = s.get("steps", "?")
        parts = [f"{s.get('model', '')}: {res} {st}st"]
        co_c = s.get("closest_offset")
        cd = s.get("closest_dist")
        if isinstance(co_c, (int, float)):
            parts.append(f"closest_off={co_c * 100:+.1f}cm")
        if isinstance(cd, (int, float)):
            parts.append(f"min_dist={cd * 100:.1f}cm")
        cs = s.get("contact_step")
        co = s.get("contact_offset")
        if cs is not None and isinstance(co, (int, float)):
            parts.append(f"contact@st{cs} ({co * 100:+.1f}cm)")
        return ", ".join(parts)

    # Build Showcase Task Cards HTML
    showcase_cards = []
    for item in SHOWCASE_TASKS:
        t = item["task"]
        vinfo = videos.get(t, {})
        g_e0 = g13["e0"]["tasks"][t]
        g_v2 = g13["v2"]["tasks"][t]
        g_s2 = g13["v31s2"]["tasks"][t]
        g_pl = g13["v31pl"]["tasks"][t]

        s20_html = ""
        if t in data["s20_tasks"]:
            l2_31 = stress["v31s2_lat2"]["tasks"][t]["pct"]
            l2_as = stress["v2_async_lat2"]["tasks"][t]["pct"]
            l2_la = stress["v2_laas_lat2"]["tasks"][t]["pct"]
            l4_31 = stress["v31s2_lat4"]["tasks"][t]["pct"]
            l4_la = stress["v2_laas_lat4"]["tasks"][t]["pct"]
            a4n_31 = (
                100.0
                * sum(stress["v31s2_accel_lat4"]["tasks"][t]["by_speed"][s][0] for s in ACCEL_NEG)
                / 40.0
            )
            a4n_la = (
                100.0
                * sum(stress["v2_laas_accel_lat4"]["tasks"][t]["by_speed"][s][0] for s in ACCEL_NEG)
                / 40.0
            )
            s20_html = (
                f"<div class='stat-row'><span>Stress Test:</span>"
                f"<code>L2: v31 {l2_31:.1f}% vs async {l2_as:.1f}% / LAAS {l2_la:.1f}%</code> | "
                f"<code>L4: v31 {l4_31:.1f}% vs LAAS {l4_la:.1f}%</code> | "
                f"<code>Decel+L4: v31 <b>{a4n_31:.1f}%</b> vs LAAS {a4n_la:.1f}%</code></div>"
            )

        live_html = ""
        if vinfo.get("pair_mp4"):
            p_stem = Path(vinfo["pair_mp4"]).stem
            prec = live_pairs.get(p_stem)
            if prec:
                live_html = (
                    f"<div class='stat-row'><span>Live Rollout Telemetry:</span>"
                    f"<code>{html.escape(_fmt_live_side(prec['left']))}</code> | "
                    f"<code>{html.escape(_fmt_live_side(prec['right']))}</code></div>"
                )

        vid_id = f"caseVid_{t}"
        badge_id = f"caseBadge_{t}"
        spd_val = vinfo.get("speed")
        spd_note = f" · v={spd_val:.2f} m/s" if isinstance(spd_val, (int, float)) else ""
        tabs_html: list[str] = []

        if vinfo.get("pair_mp4"):
            default_src = vinfo["pair_mp4"]
            default_poster = vinfo.get("pair_poster") or ""
            default_badge = "Paired Live Model Rollout (Side-by-Side SAPIEN)"
            default_cls = "live"
            tabs_html.append(
                f"<button type='button' class='vtab active' data-vid='{vid_id}' data-badge='{badge_id}' "
                f"data-src='{html.escape(vinfo['pair_mp4'])}' data-poster='{html.escape(default_poster)}' "
                f"data-label='{html.escape(default_badge)}' data-cls='live' onclick='switchCaseVideo(this)'>Live Paired Rollout</button>"
            )
            if vinfo.get("expert_mp4"):
                lbl_e = f"Expert Reference Demo (Exterior + Wrist{spd_note})"
                tabs_html.append(
                    f"<button type='button' class='vtab' data-vid='{vid_id}' data-badge='{badge_id}' "
                    f"data-src='{html.escape(vinfo['expert_mp4'])}' data-poster='{html.escape(vinfo.get('expert_poster') or '')}' "
                    f"data-label='{html.escape(lbl_e)}' data-cls='expert' onclick='switchCaseVideo(this)'>Dual-View (Ext+Wrist)</button>"
                )
            strip_block = (
                f"<img class='strip' src='{html.escape(vinfo['pair_strip'])}' alt='Paired Rollout Strip'/>"
                if vinfo.get("pair_strip")
                else ""
            )
        elif vinfo.get("expert_mp4"):
            default_src = vinfo["expert_mp4"]
            default_poster = vinfo.get("expert_poster") or ""
            default_badge = f"Expert Reference Demo (Exterior + Wrist{spd_note})"
            default_cls = "expert"
            tabs_html.append(
                f"<button type='button' class='vtab active' data-vid='{vid_id}' data-badge='{badge_id}' "
                f"data-src='{html.escape(default_src)}' data-poster='{html.escape(default_poster)}' "
                f"data-label='{html.escape(default_badge)}' data-cls='expert' onclick='switchCaseVideo(this)'>Dual-View (Ext+Wrist)</button>"
            )
            strip_block = (
                f"<img class='strip' src='{html.escape(vinfo['expert_strip'])}' alt='Expert Frames Strip'/>"
                if vinfo.get("expert_strip")
                else ""
            )
        else:
            default_src = ""
            default_poster = ""
            default_badge = "Chưa có video"
            default_cls = ""
            strip_block = ""

        if vinfo.get("speedcmp_mp4"):
            sl_s = vinfo.get("slow_speed") or 0.12
            fa_s = vinfo.get("fast_speed") or 0.38
            lbl_s = f"Expert Reference Demo — Slow (v={sl_s:.2f}) vs Fast (v={fa_s:.2f} m/s)"
            tabs_html.append(
                f"<button type='button' class='vtab' data-vid='{vid_id}' data-badge='{badge_id}' "
                f"data-src='{html.escape(vinfo['speedcmp_mp4'])}' data-poster='{html.escape(vinfo.get('speedcmp_poster') or '')}' "
                f"data-label='{html.escape(lbl_s)}' data-cls='speed' onclick='switchCaseVideo(this)'>So sánh Slow vs Fast</button>"
            )

        vid_badge = f"<span id='{badge_id}' class='vbadge {default_cls}'>{html.escape(default_badge)}</span>"
        vtabs_block = f"<div class='vtabs'>{''.join(tabs_html)}</div>" if len(tabs_html) > 1 else ""
        if default_src:
            poster_attr = f" poster='{html.escape(default_poster)}'" if default_poster else ""
            vid_block = (
                f"<video id='{vid_id}' controls playsinline muted loop preload='metadata'{poster_attr} "
                f"src='{html.escape(default_src)}'></video>"
            )
        else:
            vid_block = ""

        cause_parts = html.escape(item["cause"]).split("`")
        cause_fmt = "".join(f"<code>{p}</code>" if idx % 2 == 1 else p for idx, p in enumerate(cause_parts))
        fix_parts = html.escape(item["fix"]).split("`")
        fix_fmt = "".join(f"<code>{p}</code>" if idx % 2 == 1 else p for idx, p in enumerate(fix_parts))

        card = f"""
        <article class="case-card">
          <div class="case-head">
            <div>
              <h3>{html.escape(t)} <small>({html.escape(TASK_DESCS.get(t, ""))})</small></h3>
              <p class="case-sub">{html.escape(item["pair_desc"])}</p>
            </div>
            <span class="pill {item["badge"]}">{html.escape(item["tag"])}</span>
          </div>
          <div class="case-grid">
            <div class="case-media">
              <div class="vhead">{vid_badge}</div>
              {vtabs_block}
              {vid_block}
              {strip_block}
            </div>
            <div class="case-body">
              <div class="stat-row">
                <span>g13 (260 ep):</span>
                <code>e0={g_e0["pct"]:.1f}%</code> ·
                <code>v2={g_v2["pct"]:.1f}%</code> ·
                <code>v31s2={g_s2["pct"]:.1f}%</code> ·
                <code>v31pl={g_pl["pct"]:.1f}%</code>
                <span class="muted">(v2 ef={g_v2["early_fail"]}, to={g_v2["timeout"]} | v31s2 ef={g_s2["early_fail"]}, to={g_s2["timeout"]})</span>
              </div>
              {s20_html}
              {live_html}
              <div class="explain-box"><b>Nguyên nhân vật lý &amp; mô hình:</b> {cause_fmt}</div>
              <div class="fix-box"><b>Hướng xử lý:</b> {fix_fmt}</div>
            </div>
          </div>
        </article>
        """
        showcase_cards.append(card)

    live_count = sum(1 for v in videos.values() if v.get("pair_mp4"))
    if live_count > 0:
        cases_callout_html = (
            f"<div class='callout info'>"
            f"<b>Video Rollout Trực Tiếp ({live_count} cặp đối chiếu hai bên từ SAPIEN + <code>--record-contact</code>):</b> "
            f"Mỗi thẻ hiển thị hai mô hình chạy <b>cùng một seed, cùng vật thể và cùng tốc độ băng tải</b> cạnh nhau để nhìn rõ nguyên nhân thắng/thua (trễ bước, rung pha, overshoot khi giảm tốc, kẹp sai vị trí hoặc lỗi latch). Bấm tab phía trên từng video để chuyển sang <b>Dual-View (Exterior + Wrist)</b> hoặc <b>So sánh Slow vs Fast</b> từ SWEEP-80."
            f"</div>"
        )
    else:
        cases_callout_html = (
            "<div class='callout warn'>"
            "<b>Ghi chú minh họa video:</b> Các clip bên dưới được trích nguyên bản từ dữ liệu chuẩn SWEEP-80 (<code>Expert Reference Demo</code> ghép song song <b>Exterior + Wrist Cam</b> và đối chiếu <b>Slow vs Fast</b>) kèm 4 khung hình tiến trình vật lý. Script <a href='record_demo_videos.sh'><code>record_demo_videos.sh</code></a> / <a href='record_demo_videos.slurm'><code>record_demo_videos.slurm</code></a> đã được đóng gói sẵn để quay đối chiếu trực tiếp hai bên (<i>Paired Live Model Rollout</i>)."
            "</div>"
        )

    # Pre-dispatch block if any results exist
    predisp_html = ""
    if data["predispatch"]:
        rows_pd = "".join(
            f"<tr><td><code>{html.escape(p['dir'])}</code></td><td>{p['summary']['cells']}/80</td>"
            f"<td><b>{p['summary']['pct']:.2f}%</b> ({p['summary']['ok']}/{p['summary']['ep']})</td></tr>"
            for p in data["predispatch"]
        )
        predisp_html = f"""
        <div class="callout info">
          <b>Kết quả Pre-Dispatch (0 Retrain):</b>
          <table class="mini-tbl"><thead><tr><th>Arm</th><th>Cells</th><th>Success</th></tr></thead><tbody>{rows_pd}</tbody></table>
        </div>"""

    # Build JSON payload for client-side interactive tables
    js_g13_rows = []
    for t in data["all_tasks"]:
        v2p = g13["v2"]["tasks"][t]["pct"]
        e0p = g13["e0"]["tasks"][t]["pct"]
        s2p = g13["v31s2"]["tasks"][t]["pct"]
        plp = g13["v31pl"]["tasks"][t]["pct"]
        js_g13_rows.append(
            {
                "task": t,
                "e0": e0p,
                "v2": v2p,
                "v31s2": s2p,
                "v31pl": plp,
                "dv2": round(v2p - e0p, 1),
                "ds2": round(s2p - v2p, 1),
                "ef_v2": g13["v2"]["tasks"][t]["early_fail"],
                "to_v2": g13["v2"]["tasks"][t]["timeout"],
                "steps_ok": g13["v2"]["tasks"][t]["avg_steps_ok"],
            }
        )

    js_stress_rows = []
    for t in data["s20_tasks"]:

        def _sub(ak: str, spds: list[str] | None = None, task: str = t) -> float:
            td = stress[ak]["tasks"][task]
            if spds is None:
                return td["pct"]
            o = sum(td["by_speed"][s][0] for s in spds)
            e = sum(td["by_speed"][s][1] for s in spds)
            return round(100.0 * o / max(e, 1), 1)

        js_stress_rows.append(
            {
                "task": t,
                "l0_v2": b20["v2"]["tasks"][t]["pct"],
                "l0_v31": b20["v31s2"]["tasks"][t]["pct"],
                "l2_v31": _sub("v31s2_lat2"),
                "l2_asy": _sub("v2_async_lat2"),
                "l2_laa": _sub("v2_laas_lat2"),
                "l4_v31": _sub("v31s2_lat4"),
                "l4_asy": _sub("v2_async_lat4"),
                "l4_laa": _sub("v2_laas_lat4"),
                "ac_v31": _sub("v31s2_accel"),
                "ac_v2": _sub("v2_accel"),
                "a4n_v31": _sub("v31s2_accel_lat4", ACCEL_NEG),
                "a4n_laa": _sub("v2_laas_accel_lat4", ACCEL_NEG),
                "a4p_v31": _sub("v31s2_accel_lat4", ACCEL_POS),
                "a4p_laa": _sub("v2_laas_accel_lat4", ACCEL_POS),
            }
        )

    s20_set = set(data["s20_tasks"])
    stress_by_task = {r["task"]: r for r in js_stress_rows}
    js_video_gallery = []
    for t in data["all_tasks"]:
        vinfo = videos.get(t, {})
        v2p = g13["v2"]["tasks"][t]["pct"]
        e0p = g13["e0"]["tasks"][t]["pct"]
        s2p = g13["v31s2"]["tasks"][t]["pct"]
        plp = g13["v31pl"]["tasks"][t]["pct"]
        sr = stress_by_task.get(t)
        a4n_v31 = sr["a4n_v31"] if sr else None
        a4n_laa = sr["a4n_laa"] if sr else None
        js_video_gallery.append(
            {
                "task": t,
                "prompt": vinfo.get("prompt", ""),
                "mp4": vinfo.get("expert_mp4", ""),
                "poster": vinfo.get("expert_poster", ""),
                "pair_mp4": vinfo.get("pair_mp4"),
                "pair_poster": vinfo.get("pair_poster"),
                "speed": vinfo.get("speed", 0.0),
                "length": vinfo.get("length", 0),
                "speedcmp_mp4": vinfo.get("speedcmp_mp4"),
                "speedcmp_poster": vinfo.get("speedcmp_poster"),
                "slow_speed": vinfo.get("slow_speed"),
                "fast_speed": vinfo.get("fast_speed"),
                "e0": e0p,
                "v2": v2p,
                "v31s2": s2p,
                "v31pl": plp,
                "dv2": round(v2p - e0p, 1),
                "ds2": round(s2p - v2p, 1),
                "in_s20": t in s20_set,
                "l2_v31": sr["l2_v31"] if sr else None,
                "l4_v31": sr["l4_v31"] if sr else None,
                "a4n_v31": a4n_v31,
                "a4n_laa": a4n_laa,
                "a4n_diff": round(a4n_v31 - a4n_laa, 1)
                if (a4n_v31 is not None and a4n_laa is not None)
                else None,
            }
        )

    # Telemetry rows
    tel_rows_html = "".join(
        f"<tr><td><b>{html.escape(name)}</b></td><td>{t['episodes_logged']:,}</td><td>{t['avg_fast']}</td>"
        f"<td>{t['avg_slow']}</td><td>{t['ratio']:.3f}</td><td>{t['avg_phase_replans']}</td>"
        f"<td>{t['avg_cap_replans']} ({t['cap_ep_pct']}%)</td>"
        f"<td>{t['avg_adapt_replans']} ({t['adapt_ep_pct']}%)</td><td>{t['avg_ms']} ms</td></tr>"
        for name, t in data["telemetry"]
    )

    stress_rows_html = "".join(
        f"<tr><td>{html.escape(s['group'])}</td><td><b>{html.escape(s['label'])}</b></td>"
        f"<td>{s['summary']['ok']:,}/{s['summary']['ep']:,}</td>"
        f"<td><b>{s['summary']['pct']:.2f}%</b></td>"
        f"<td>{s['summary']['slow_calls_per_ep']:.1f}</td>"
        f"<td>{s['summary']['early_fail']} / {s['summary']['timeout']}</td>"
        f"<td><code>{' | '.join(f'{sp}={vals[2]:.1f}%' for sp, vals in s['summary']['by_speed'].items())}</code></td></tr>"
        for _, s in stress.items()
    )

    template = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Phân Tích Thí Nghiệm SWEEP-80: Clock-DEM v2 &amp; PhaseLock-DEM v3.1</title>
<style>
  :root {
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --line: #e2e8f0; --blue: #2563eb; --green: #059669; --amber: #d97706; --red: #dc2626;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.55; }
  .layout { display: grid; grid-template-columns: 250px 1fr; min-height: 100vh; }
  aside { position: sticky; top: 0; height: 100vh; overflow-y: auto; background: #0f172a; color: #e2e8f0; padding: 20px 16px; }
  aside h1 { font-size: 15px; margin: 0 0 6px; color: #ffffff; line-height: 1.35; }
  aside .sub { font-size: 12px; color: #94a3b8; margin-bottom: 18px; }
  aside a { display: block; color: #cbd5e1; text-decoration: none; padding: 7px 10px; border-radius: 6px; font-size: 13px; margin-bottom: 3px; }
  aside a:hover { background: #1e293b; color: #ffffff; }
  main { padding: 26px 34px; max-width: 1440px; }
  header.hero { background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: white; padding: 24px 28px; border-radius: 12px; margin-bottom: 22px; }
  header.hero h2 { margin: 0 0 6px; font-size: 22px; }
  header.hero p { margin: 0; color: #cbd5e1; font-size: 14px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(180px, 1fr)); gap: 14px; margin-bottom: 24px; }
  .kpi { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; border-top: 4px solid var(--blue); }
  .kpi.green { border-top-color: var(--green); }
  .kpi.amber { border-top-color: var(--amber); }
  .kpi.dark { border-top-color: #0f172a; }
  .kpi .k-lbl { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; }
  .kpi .k-val { font-size: 26px; font-weight: 800; margin: 4px 0; }
  .kpi .k-note { font-size: 12px; color: var(--muted); }
  section { margin-bottom: 32px; }
  h2.sec-title { font-size: 18px; border-bottom: 2px solid var(--line); padding-bottom: 8px; margin: 0 0 14px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 18px; margin-bottom: 16px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .plot-img { width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--line); display: block; }
  .takeaway { margin-top: 10px; padding: 10px 12px; background: #f1f5f9; border-left: 4px solid var(--blue); border-radius: 4px; font-size: 13.5px; }
  .takeaway.green { border-left-color: var(--green); background: #ecfdf5; }
  .takeaway.amber { border-left-color: var(--amber); background: #fffbeb; }
  .callout { padding: 12px 16px; border-radius: 8px; border: 1px solid var(--line); margin-bottom: 14px; font-size: 13.5px; }
  .callout.info { background: #eff6ff; border-color: #bfdbfe; }
  .callout.warn { background: #fffbeb; border-color: #fde68a; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; background: var(--card); }
  th, td { padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: left; }
  th { background: #f1f5f9; font-weight: 700; position: sticky; top: 0; cursor: pointer; user-select: none; }
  tr:hover td { background: #f8fafc; }
  .tbl-wrap { max-height: 520px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; }
  .controls { display: flex; gap: 10px; margin-bottom: 10px; align-items: center; flex-wrap: wrap; }
  input[type=search], select { padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }
  .case-card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .case-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; border-bottom: 1px solid var(--line); padding-bottom: 8px; }
  .case-head h3 { margin: 0; font-size: 16px; }
  .case-head small { font-weight: 400; color: var(--muted); font-size: 13px; }
  .case-sub { margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }
  .pill { font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 999px; white-space: nowrap; }
  .pill.ok { background: #dcfce7; color: #166534; }
  .pill.warn { background: #fef3c7; color: #92400e; }
  .pill.bad { background: #fee2e2; color: #991b1b; }
  .case-grid { display: grid; grid-template-columns: 440px 1fr; gap: 16px; align-items: start; }
  .case-media video { width: 100%; border-radius: 6px; border: 1px solid var(--line); background: #0f172a; }
  .case-media img.strip { width: 100%; margin-top: 6px; border-radius: 4px; border: 1px solid var(--line); }
  .vhead { margin-bottom: 6px; }
  .vbadge { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 4px; background: #e2e8f0; color: #334155; display: inline-block; }
  .vbadge.expert { background: #dbeafe; color: #1e40af; }
  .vbadge.speed { background: #fef3c7; color: #92400e; }
  .vbadge.live { background: #dcfce7; color: #166534; }
  .vtabs { display: flex; gap: 6px; margin-bottom: 8px; flex-wrap: wrap; }
  .vtab { border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; font-size: 12px; font-weight: 600; padding: 4px 9px; border-radius: 6px; cursor: pointer; }
  .vtab.active { background: #0f172a; color: #ffffff; border-color: #0f172a; }
  .filter-bar { display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 10px; }
  .fbtn { border: 1px solid #cbd5e1; background: #ffffff; color: #334155; font-size: 12.5px; font-weight: 600; padding: 5px 11px; border-radius: 999px; cursor: pointer; }
  .fbtn:hover { background: #f1f5f9; }
  .fbtn.active { background: var(--blue); color: #ffffff; border-color: var(--blue); }
  .vid-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 16px; }
  .vid-card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
  .vid-card video { width: 100%; border-radius: 6px; border: 1px solid var(--line); background: #0f172a; display: block; }
  .vid-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .vid-top h4 { margin: 0; font-size: 14.5px; }
  .vid-meta { display: flex; gap: 5px; flex-wrap: wrap; align-items: center; font-size: 11.5px; }
  .tag-spd { background: #e2e8f0; color: #1e293b; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
  .tag-s20 { background: #dcfce7; color: #166534; padding: 1px 6px; border-radius: 4px; font-weight: 700; }
  .vid-prompt { margin: 0; font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .vid-scores { display: flex; gap: 6px; flex-wrap: wrap; font-size: 12px; }
  .sc-chip { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .vid-stress { font-size: 11.5px; background: #ecfdf5; border-left: 3px solid var(--green); padding: 4px 7px; border-radius: 4px; color: #065f46; }
  .vid-foot { display: flex; justify-content: space-between; align-items: center; margin-top: auto; padding-top: 4px; }
  .play-btn { border: 1px solid #cbd5e1; background: #f8fafc; color: #0f172a; font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 5px; cursor: pointer; }
  .play-btn:hover { background: #e0f2fe; border-color: #38bdf8; }
  .modal-backdrop { display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.72); z-index: 1000; align-items: center; justify-content: center; padding: 18px; }
  .modal-backdrop.open { display: flex; }
  .modal-box { background: #ffffff; border-radius: 12px; max-width: 720px; width: 100%; padding: 18px; box-shadow: 0 20px 50px rgba(0,0,0,0.35); }
  .modal-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 10px; }
  .modal-head h3 { margin: 0; font-size: 18px; }
  .modal-close { border: none; background: #f1f5f9; color: #0f172a; font-size: 20px; line-height: 1; width: 32px; height: 32px; border-radius: 8px; cursor: pointer; }
  .modal-close:hover { background: #e2e8f0; }
  .modal-box video { width: 100%; border-radius: 8px; background: #0f172a; margin-bottom: 10px; }
  .stat-row { font-size: 13px; margin-bottom: 8px; }
  .muted { color: var(--muted); font-size: 12px; }
  .explain-box { background: #f8fafc; padding: 10px 12px; border-radius: 6px; font-size: 13.5px; margin-bottom: 8px; border-left: 3px solid #64748b; }
  .fix-box { background: #ecfdf5; padding: 8px 12px; border-radius: 6px; font-size: 13px; border-left: 3px solid var(--green); }
  code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .roadmap li { margin-bottom: 8px; }
  @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } aside { position: static; height: auto; } .kpi-grid, .grid-2, .case-grid, .vid-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="layout">
  <aside>
    <h1>SWEEP-80 Debug Atlas</h1>
    <div class="sub">Clock-DEM v2 &amp; PhaseLock v3.1<br/>__TOTAL_EPS__ Episodes Thực Tế</div>
    <a href="#overview">1. Tổng Quan &amp; KPI</a>
    <a href="#g13">2. Full 80 Task (g13, L=0)</a>
    <a href="#stress">3. Stress Test (Latency &amp; Accel)</a>
    <a href="#telemetry">4. Telemetry PhaseLockRuntime</a>
    <a href="#cases">5. Debug 12 Task Tiêu Biểu (Live Rollout + Dual-View + Slow/Fast)</a>
    <a href="#gallery">6. Thư Viện Video 80 Task (Exterior + Wrist)</a>
    <a href="#table-g13">7. Bảng Tương Tác 80 Task</a>
    <a href="#table-stress">8. Bảng Tương Tác Stress 20 Task</a>
    <a href="#roadmap">9. Kết Luận &amp; Roadmap v3.2</a>
  </aside>

  <main>
    <header class="hero">
      <h2>Báo Cáo Forensic &amp; Debug Toàn Diện: Clock-DEM v2 vs PhaseLock-DEM v3.1</h2>
      <p>Phân tích trực tiếp từ log vật lý của __TOTAL_EPS__ episodes trên SWEEP-Bench (4 mô hình full 80-task × 13 tốc độ = 83,200 ep + 13 arm Stress Test = 20,800 ep), đối chiếu predicate trong mã nguồn SWEEP-Bench và video minh họa H.264.</p>
    </header>

    <section id="overview">
      <div class="kpi-grid">
        <div class="kpi">
          <div class="k-lbl">Clock-DEM v2 (SWEEP-80 g13)</div>
          <div class="k-val" style="color:var(--blue)">__V2_G13__%</div>
          <div class="k-note">14,693 / 20,800 ep · <b>+8.82 pp</b> vs e0 (__E0_G13__%) · 1,040/1,040 cell</div>
        </div>
        <div class="kpi green">
          <div class="k-lbl">PhaseLock v3.1 S2 (g13, L=0)</div>
          <div class="k-val" style="color:var(--green)">__V31S2_G13__%</div>
          <div class="k-note">14,242 / 20,800 ep · <b>+6.65 pp</b> vs e0 · v31_pl (E2E): __V31PL_G13__%</div>
        </div>
        <div class="kpi green">
          <div class="k-lbl">Kháng Trễ L=2 (100ms, sub20)</div>
          <div class="k-val" style="color:var(--green)">__L2_V31__%</div>
          <div class="k-note">vs v2 async <b>__L2_ASY__%</b> (+45.8 pp) &amp; conc <b>4.88%</b> cùng slow budget</div>
        </div>
        <div class="kpi dark">
          <div class="k-lbl">Vương Miện Accel + Trễ L=4</div>
          <div class="k-val" style="color:#0f172a">__A4_V31__%</div>
          <div class="k-note">Thắng mọi baseline kể cả LAAS (__A4_LAA__%, ít hơn 2.2× slow call)</div>
        </div>
      </div>

      __PREDISP_HTML__

      <div class="callout info">
        <b>Tóm tắt bản chất vấn đề vì sao kết quả cao/thấp giữa các thí nghiệm:</b>
        (1) Ở <code>L=0</code> tốc độ hằng số, <b>Clock-DEM v2</b> gần như đạt giới hạn tối ưu của kiến trúc open-loop 1-frame; <b>PhaseLock v3.1</b> thua nhẹ <code>-2.17 pp</code> chủ yếu vì servo tạo rung pha <code>delta_s</code> trên các task có latch chống nhấc/xê dịch cực nhạy (<code>PinRelease -23.5 pp</code>, <code>SelectorSet -11.5 pp</code>), dù lại thắng trên các task khớp xoay động lực (<code>FlipLid +9.2 pp</code>, <code>ReadPresent +7.7 pp</code>).
        (2) Khi đưa vào điều kiện thực tế có <b>độ trễ suy luận (100–200 ms)</b> và <b>biến thiên tốc độ (<code>--accel</code>)</b>, mô hình chunk mở <code>v2 async/concurrent</code> sụp xuống <code>2–12%</code>, trong khi <code>PhaseLock</code> thắng cả <code>LAAS</code> trên <b>giảm tốc + trễ 200ms</b> (tới <code>+72.5 pp</code> trên <code>ScoopBall</code>).
        (3) Hai nút thắt dễ sửa nhất vừa được tìm ra là: <code>cap_replan</code> kích hoạt trễ trên <b>27% số tập ở L=4</b> (do không pre-dispatch sớm <code>L</code> bước) và ngưỡng <code>replan_err_threshold=0.35</code> bị câm (chỉ bật ở <code>0–4.3%</code> tập).
      </div>
    </section>

    <section id="g13">
      <h2 class="sec-title">2. Kết Quả Full 80-Task (g13, 13 tốc độ × 20 ep/cell = 20,800 ep/model)</h2>
      <div class="grid-2">
        <div class="card">
          <img class="plot-img" src="plots/01_g13_speed_curves.png" alt="13-speed curves"/>
          <div class="takeaway"><b>Độ ổn định theo tốc độ:</b> <code>v2</code> duy trì 68.5–72.3% suốt dải 0.10–0.40 m/s. Khoảng cách <code>v31_stage2 − v2</code> chỉ là <code>-1.2 pp</code> ở tốc độ chậm (0.10–0.175) và nới lên <code>-3.5 pp</code> ở dải nhanh (0.325–0.40) vì rung pha <code>delta_s</code> nhạy hơn khi vật trôi nhanh.</div>
        </div>
        <div class="card">
          <img class="plot-img" src="plots/02_g13_failure_taxonomy.png" alt="Failure taxonomy"/>
          <div class="takeaway"><b>Cấu trúc lỗi (Taxonomy):</b> Trên cả 4 mô hình, <b>~77% tổng số lỗi là <code>Early-Fail</code></b> (vật trôi khỏi băng tải hoặc chạm latch hỏng vĩnh viễn trước step ~170), chỉ ~23% là <code>Timeout</code> (tay kẹt không thả ở step 300). <code>WipeBoard</code> (92% early-fail) và <code>ScanAim</code> (88% early-fail) thất bại do không có phản hồi lực/lịch sử nhiều bước.</div>
        </div>
      </div>
      <div class="card">
        <img class="plot-img" src="plots/03_g13_top_task_deltas.png" alt="Top task deltas"/>
        <div class="takeaway amber"><b>Vì sao Stage-2 đóng băng (68.47%) tốt hơn E2E Joint <code>v31_phaselock</code> (66.87%)?</b> Khi train E2E có <code>clock_align=0.5</code> + <code>curve_phase_direct=true</code>, <code>SelectorSet</code> rớt thảm <b>-54.2 pp</b> (`76.5% → 22.3%`) và <code>SideLabel</code> giảm -19.6 pp do đồng hồ bị kéo giãn làm mờ vị trí dừng chính xác. Đóng băng slow planner từ `v2` giữ an toàn hình học B-spline mà vẫn cho phép servo cải thiện các task cần khớp nhịp như <code>FlipLid (+9.2 pp)</code>, <code>ReadPresent (+7.7 pp)</code>.</div>
      </div>
      <div class="card">
        <img class="plot-img" src="plots/04_g13_80task_heatmap.png" alt="80-task heatmap"/>
      </div>
    </section>

    <section id="stress">
      <h2 class="sec-title">3. Stress Test: Inference Latency (L=2, L=4) &amp; Belt Acceleration (--accel, subset=20)</h2>
      <div class="card" style="overflow-x:auto">
        <table>
          <thead><tr><th>Điều kiện</th><th>Model / Cơ chế</th><th>Success / Total</th><th>Success Rate</th><th>Slow calls/ep</th><th>Early-Fail / Timeout</th><th>Chi tiết theo tốc độ / gia tốc</th></tr></thead>
          <tbody>__STRESS_ROWS__</tbody>
        </table>
      </div>
      <div class="grid-2">
        <div class="card">
          <img class="plot-img" src="plots/05_stress_latency_pareto.png" alt="Latency & Pareto"/>
          <div class="takeaway green"><b>Đồ thị Pareto Compute-Accuracy:</b> Cùng ngân sách ~15–16 slow call/ep, <code>PhaseLock</code> thắng <code>v2 async</code> tới <b>+45.8 pp ở L=2</b> (58.44% vs 12.62%) và <b>+33.0 pp ở L=4</b> (36.00% vs 3.00%). Khi có cả <code>--accel + L=4</code>, điểm <code>v31_stage2 (15.9 slow/ep, 27.94%)</code> nằm hẳn trên biên Pareto tối ưu, vừa <b>nhanh hơn 2.2×</b> vừa <b>cao hơn +2.56 pp</b> so với <code>v2 LAAS</code> (35.2 slow/ep, 25.38%).</div>
        </div>
        <div class="card">
          <img class="plot-img" src="plots/06_stress_accel_asymmetry.png" alt="Acceleration asymmetry"/>
          <div class="takeaway green"><b>Phát hiện bất đối xứng Giảm tốc vs Tăng tốc (<code>--accel + L=4</code>):</b> Ở giảm tốc (<code>A4-</code>: tốc độ vào cao nhưng giảm nhanh, token tốc độ bị lỗi thời theo hướng quá nhanh), <code>LAAS</code> nhảy mù trên chunk cũ gây overshoot nên sụp đổ, còn <code>PhaseLock</code> hãm pha closed-loop theo ảnh live thắng áp đảo: <b>ScoopBall +72.5 pp</b> (90.0% vs 17.5%), <b>DivertPick +52.5 pp</b>, <b>HookRail +52.5 pp</b>, <b>DoorClose +42.5 pp</b>, <b>DrawerClose +42.5 pp</b>. Ngược lại ở tăng tốc dương (<code>A4+</code>), <code>PhaseLock</code> bị tụt do đợi quá sâu tới đuôi chunk trước khi gọi lại (cơ chế đã sửa trong <code>latency_predispatch</code>).</div>
        </div>
      </div>
      <div class="card">
        <img class="plot-img" src="plots/07_stress_20task_matrix.png" alt="Stress 20-task matrix"/>
      </div>
    </section>

    <section id="telemetry">
      <h2 class="sec-title">4. Forensic Telemetry Từ PhaseLockRuntime Server Logs</h2>
      <div class="card">
        <img class="plot-img" src="plots/08_phaselock_telemetry.png" alt="PhaseLock telemetry"/>
        <table style="margin-top:14px">
          <thead><tr><th>Run</th><th>Episodes Logged</th><th>Fast/ep</th><th>Slow/ep</th><th>Ratio</th><th>Phase Replans</th><th>Cap Replans (% ep)</th><th>Adaptive Replans (% ep)</th><th>Mean Server Step</th></tr></thead>
          <tbody>__TEL_ROWS__</tbody>
        </table>
        <div class="takeaway amber">
          <b>Hai lỗi cấu hình runtime phát hiện trực tiếp từ log:</b>
          (1) <b><code>replan_err_threshold = 0.35</code> gần như chết:</b> ngay cả khi băng tải tăng/giảm tốc <code>--accel + L=4</code>, chỉ có <b>2.4%–4.3%</b> số tập kích hoạt adaptive replan (và 0.0% ở g13!), khiến servo không tự xin kế hoạch mới khi hình học quỹ đạo lệch khỏi vật thể.
          (2) <b><code>cap_replans</code> tăng từ 18.7% (L=0) lên 27.0%–27.5% (L=4 / Accel):</b> vì runtime đợi tận step ~8 (`s_k >= 0.50*alpha`) mới gọi slow planner, cộng 4 step trễ làm pha kẹt ở cuối chunk (`step 12`), giải thích trực tiếp trận thua ở <code>HookRail (20% vs 95%)</code> và các cell <code>A4+</code>.
        </div>
      </div>
    </section>

    <section id="cases">
      <h2 class="sec-title">5. Debug &amp; Video Minh Họa 12 Task Tiêu Biểu (Live Rollout + Dual-View + Slow/Fast)</h2>
      __CASES_CALLOUT__
      __SHOWCASE_CARDS__
    </section>

    <section id="gallery">
      <h2 class="sec-title">6. Thư Viện Video Đầy Đủ 80 Task SWEEP-80 (Exterior + Wrist Cam)</h2>
      <div class="callout info">
        <b>80/80 Task Đều Có Video Song Nhãn (Exterior + Wrist):</b> Mỗi thẻ hiển thị clip H.264 <code>Expert Reference Demo (SWEEP-80 Dataset)</code> góc <code>Exterior (2×2)</code> bên trái + <code>Wrist Cam</code> bên phải ở tốc độ <code>v ≈ 0.28 m/s</code>, cho phép quan sát trực tiếp hình học gắp/thả và đối chiếu tỉ lệ thành công của 4 model. Video dùng <code>preload="none"</code> + ảnh thumbnail poster để trang mở tức thì.
      </div>
      <div class="filter-bar" id="galFilters">
        <button type="button" class="fbtn active" data-filter="all" onclick="setGalFilter(this)">Tất cả (80)</button>
        <button type="button" class="fbtn" data-filter="s20" onclick="setGalFilter(this)">Stress Test subset=20 (20)</button>
        <button type="button" class="fbtn" data-filter="v2win" onclick="setGalFilter(this)">v2 Thắng Lớn (v2−e0 ≥ +15)</button>
        <button type="button" class="fbtn" data-filter="plwin" onclick="setGalFilter(this)">PhaseLock Thắng L=0</button>
        <button type="button" class="fbtn" data-filter="pldrop" onclick="setGalFilter(this)">PhaseLock Giảm Mạnh L=0</button>
        <button type="button" class="fbtn" data-filter="hard" onclick="setGalFilter(this)">Task Khó Nhất (v2 &lt; 35%)</button>
        <button type="button" class="fbtn" data-filter="decel" onclick="setGalFilter(this)">Decel+L4 Thắng Lớn</button>
      </div>
      <div class="controls">
        <input type="search" id="galSearch" placeholder="Tìm tên task hoặc instruction..." oninput="renderGallery()" style="min-width:260px"/>
        <label>Sắp xếp:
          <select id="galSort" onchange="renderGallery()">
            <option value="v2_desc">v2 Cao → Thấp</option>
            <option value="v2_asc">v2 Thấp → Cao (Task khó nhất)</option>
            <option value="dv2_desc">v2 − e0 Tăng mạnh nhất</option>
            <option value="ds2_desc">v31s2 − v2 Tăng mạnh nhất</option>
            <option value="ds2_asc">v31s2 − v2 Giảm mạnh nhất</option>
            <option value="task_asc">Tên Task A → Z</option>
          </select>
        </label>
        <span id="galCount" class="muted" style="font-weight:700">Đang hiển thị 80 / 80 video</span>
      </div>
      <div class="vid-grid" id="vidGalleryGrid"></div>
    </section>

    <section id="table-g13">
      <h2 class="sec-title">7. Bảng Tương Tác Đầy Đủ 80 Task SWEEP-80 (g13)</h2>
      <div class="controls">
        <input type="search" id="g13Search" placeholder="Tìm tên task (vd: PinRelease, Insert)..." oninput="renderG13()"/>
        <label>Sắp xếp:
          <select id="g13Sort" onchange="renderG13()">
            <option value="v2_desc">v2 Cao → Thấp</option>
            <option value="v2_asc">v2 Thấp → Cao (Task khó nhất)</option>
            <option value="dv2_desc">v2 − e0 Tăng mạnh nhất</option>
            <option value="ds2_asc">v31s2 − v2 Giảm mạnh nhất</option>
            <option value="ds2_desc">v31s2 − v2 Tăng mạnh nhất</option>
          </select>
        </label>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Task</th><th>Video</th><th>e0 (%)</th><th>v2 (%)</th><th>v31_s2 (%)</th><th>v31_pl (%)</th><th>v2−e0</th><th>v31s2−v2</th><th>v2 Early-Fail</th><th>v2 Timeout</th><th>Avg Steps (OK)</th></tr></thead>
          <tbody id="g13Body"></tbody>
        </table>
      </div>
    </section>

    <section id="table-stress">
      <h2 class="sec-title">8. Bảng Tương Tác Stress Test 20 Task (L=0 / L=2 / L=4 / Accel)</h2>
      <div class="controls">
        <input type="search" id="stressSearch" placeholder="Tìm task trong subset=20..." oninput="renderStress()"/>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Task</th><th>Video</th><th>L0 v2</th><th>L0 v31</th><th>L2 v31</th><th>L2 async</th><th>L2 LAAS</th><th>L4 v31</th><th>L4 async</th><th>L4 LAAS</th><th>Acc v31</th><th>Acc v2</th><th>A4- v31</th><th>A4- LAAS</th><th>A4+ v31</th><th>A4+ LAAS</th></tr></thead>
          <tbody id="stressBody"></tbody>
        </table>
      </div>
    </section>

    <section id="roadmap">
      <h2 class="sec-title">9. Kết Luận &amp; Kế Hoạch Nâng Cấp PhaseLock-DEM v3.2</h2>
      <div class="card">
        <ol class="roadmap">
          <li><b>[0 Retrain — Đã code &amp; test 41/41 pass] Latency-Aware Pre-Dispatch (<code>latency_predispatch=True</code>):</b> phát tín hiệu gọi slow planner sớm hơn <code>L</code> step trong <code>PhaseLockRuntime</code> (<code>policies/lerobot_policy_dem/src/lerobot_policy_dem/phase_servo.py</code>) để plan mới về kịp giữa chunk, xóa nút thắt 27% <code>cap_replans</code> trên <code>L=4</code> và <code>A4+</code>. Script <code>experiments/261202-dem-clock-sweep80/slurm/stress_test_predispatch.slurm</code> đã sẵn sàng chạy ngay khi GPU trống.</li>
          <li><b>[0 Retrain] Bật lại Adaptive Replan đúng ngưỡng (<code>REPLAN_ERR_THRESH=0.08–0.12</code> thay vì <code>0.35</code>):</b> mở khóa khả năng phát hiện lệch quỹ đạo thật trên <code>--accel</code> và va chạm bất thường.</li>
          <li><b>[0 Retrain / Tinh chỉnh nhỏ] Deadzone pha cho <code>on-track L=0</code>:</b> chỉ áp dụng hiệu chỉnh <code>delta_s</code> khi vượt deadzone (ví dụ <code>|delta_s| &gt; 0.015</code> hoặc khi <code>|v_accel|</code>/trễ xuất hiện) nhằm loại bỏ dao động vi mô làm hỏng các task latch siêu nhạy như <code>PinRelease</code>, đưa <code>L=0</code> từ <code>68.47%</code> về sát <code>70.6%+</code> của <code>v2</code>.</li>
          <li><b>[Retrain thế hệ mới] Bổ sung bộ nhớ ngắn hạn (<code>history_buckets &gt; 0</code>):</b> giải quyết trực tiếp nhóm task đa pha/tiếp xúc tì lực như <code>WipeBoard (0%)</code> và <code>ScanAim (2–4%)</code> đang chiếm phần đáy bảng SWEEP-80.</li>
        </ol>
      </div>
    </section>
  </main>
</div>

<div id="videoModal" class="modal-backdrop" onclick="if (event.target === this) closeVideoModal()">
  <div class="modal-box" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
    <div class="modal-head">
      <div>
        <h3 id="modalTitle">Task</h3>
        <div id="modalPrompt" class="muted"></div>
      </div>
      <button type="button" class="modal-close" aria-label="Đóng" onclick="closeVideoModal()">&times;</button>
    </div>
    <div class="vhead" style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <span id="modalBadge" class="vbadge expert">Expert Reference Demo (SWEEP-80 Dataset)</span>
      <div id="modalTabs" class="vtabs" style="margin:0"></div>
    </div>
    <video id="modalVideo" controls playsinline muted loop></video>
    <div id="modalStats" class="stat-row"></div>
  </div>
</div>

<script>
const G13_ROWS = __G13_JSON__;
const STRESS_ROWS = __STRESS_JSON__;
const VIDEO_GALLERY = __GALLERY_JSON__;
const GALLERY_MAP = Object.fromEntries(VIDEO_GALLERY.map(r => [r.task, r]));
let activeGalFilter = "all";

function escHtml(s) {
  return String(s || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtDelta(v) {
  const cls = v >= 0 ? "color:#059669;font-weight:700" : "color:#dc2626;font-weight:700";
  return `<span style="${cls}">${v >= 0 ? "+" : ""}${v.toFixed(1)}</span>`;
}

function switchCaseVideo(btn) {
  const vid = document.getElementById(btn.dataset.vid);
  const badge = document.getElementById(btn.dataset.badge);
  if (!vid) return;
  const wasPlaying = !vid.paused;
  btn.parentElement.querySelectorAll(".vtab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  vid.poster = btn.dataset.poster || "";
  vid.src = btn.dataset.src || "";
  if (badge) {
    badge.textContent = btn.dataset.label || "";
    badge.className = "vbadge " + (btn.dataset.cls || "expert");
  }
  vid.load();
  if (wasPlaying) vid.play().catch(() => {});
}

function setGalFilter(btn) {
  activeGalFilter = btn.dataset.filter || "all";
  document.querySelectorAll("#galFilters .fbtn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderGallery();
}

function matchesGalFilter(r) {
  if (activeGalFilter === "s20") return r.in_s20;
  if (activeGalFilter === "v2win") return r.dv2 >= 15;
  if (activeGalFilter === "plwin") return r.ds2 > 0;
  if (activeGalFilter === "pldrop") return r.ds2 <= -5;
  if (activeGalFilter === "hard") return r.v2 < 35;
  if (activeGalFilter === "decel") return r.in_s20 && r.a4n_diff !== null && r.a4n_diff >= 15;
  return true;
}

function renderGallery() {
  const q = document.getElementById("galSearch").value.toLowerCase();
  const mode = document.getElementById("galSort").value;
  let rows = VIDEO_GALLERY.filter(r =>
    matchesGalFilter(r) &&
    (r.task.toLowerCase().includes(q) || (r.prompt || "").toLowerCase().includes(q))
  );
  const sorters = {
    v2_desc: (a, b) => b.v2 - a.v2,
    v2_asc: (a, b) => a.v2 - b.v2,
    dv2_desc: (a, b) => b.dv2 - a.dv2,
    ds2_desc: (a, b) => b.ds2 - a.ds2,
    ds2_asc: (a, b) => a.ds2 - b.ds2,
    task_asc: (a, b) => a.task.localeCompare(b.task),
  };
  rows.sort(sorters[mode] || sorters.v2_desc);
  document.getElementById("galCount").textContent = `Đang hiển thị ${rows.length} / ${VIDEO_GALLERY.length} video`;
  document.getElementById("vidGalleryGrid").innerHTML = rows.map(r => {
    const stressRow = r.in_s20
      ? `<div class="vid-stress">Stress: L2=${r.l2_v31.toFixed(1)}% · L4=${r.l4_v31.toFixed(1)}% · Decel+L4: <b>${r.a4n_v31.toFixed(1)}%</b> vs LAAS ${r.a4n_laa.toFixed(1)}% (${fmtDelta(r.a4n_diff)})</div>`
      : "";
    const s20Tag = r.in_s20 ? `<span class="tag-s20">subset=20</span>` : "";
    const cmpLabel = r.speedcmp_mp4 ? "Phóng to / Slow-Fast" : "Phóng to";
    return `<article class="vid-card">
      <div class="vid-top">
        <h4>${escHtml(r.task)}</h4>
        <div class="vid-meta">${s20Tag}<span class="tag-spd">v=${r.speed.toFixed(2)} m/s · ${r.length} st</span></div>
      </div>
      <video controls playsinline muted loop preload="none" poster="${escHtml(r.poster)}" src="${escHtml(r.mp4)}"></video>
      <p class="vid-prompt" title="${escHtml(r.prompt)}">${escHtml(r.prompt)}</p>
      <div class="vid-scores">
        <span class="sc-chip">e0 ${r.e0.toFixed(1)}%</span>
        <span class="sc-chip"><b>v2 ${r.v2.toFixed(1)}%</b></span>
        <span class="sc-chip">v31s2 ${r.v31s2.toFixed(1)}%</span>
        <span class="sc-chip">v31pl ${r.v31pl.toFixed(1)}%</span>
        <span class="sc-chip">Δv2 ${fmtDelta(r.dv2)}</span>
        <span class="sc-chip">Δs2 ${fmtDelta(r.ds2)}</span>
      </div>
      ${stressRow}
      <div class="vid-foot">
        <span class="vbadge expert">Expert Reference (Ext+Wrist)</span>
        <button type="button" class="play-btn" onclick="openVideoModal('${escHtml(r.task)}')">&#9654; ${cmpLabel}</button>
      </div>
    </article>`;
  }).join("");
}

function setModalSource(src, poster, badgeTxt, clsName, activeIdx) {
  const vid = document.getElementById("modalVideo");
  const badge = document.getElementById("modalBadge");
  document.querySelectorAll("#modalTabs .vtab").forEach((b, i) => {
    b.classList.toggle("active", i === activeIdx);
  });
  badge.textContent = badgeTxt;
  badge.className = "vbadge " + clsName;
  vid.poster = poster || "";
  vid.src = src || "";
  vid.load();
  vid.play().catch(() => {});
}

function openVideoModal(task) {
  const r = GALLERY_MAP[task];
  if (!r) return;
  document.getElementById("modalTitle").textContent = `${r.task} — Video Phân Tích & Reference`;
  document.getElementById("modalPrompt").textContent = r.prompt || "";
  const tabs = document.getElementById("modalTabs");
  tabs.innerHTML = "";
  const entries = [];
  if (r.pair_mp4) {
    entries.push({
      label: "Live Paired Rollout",
      src: r.pair_mp4,
      poster: r.pair_poster || "",
      badge: "Paired Live Model Rollout (Side-by-Side SAPIEN)",
      cls: "live",
    });
  }
  entries.push({
    label: `Dual-View (Ext+Wrist · v=${r.speed.toFixed(2)})`,
    src: r.mp4,
    poster: r.poster || "",
    badge: `Expert Reference Demo (Exterior + Wrist · v=${r.speed.toFixed(2)} m/s)`,
    cls: "expert",
  });
  if (r.speedcmp_mp4) {
    entries.push({
      label: `Slow vs Fast (${(r.slow_speed || 0.12).toFixed(2)} vs ${(r.fast_speed || 0.38).toFixed(2)})`,
      src: r.speedcmp_mp4,
      poster: r.speedcmp_poster || "",
      badge: "Expert Reference Demo — Slow vs Fast",
      cls: "speed",
    });
  }
  entries.forEach((ent, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "vtab" + (idx === 0 ? " active" : "");
    b.textContent = ent.label;
    b.onclick = () => setModalSource(ent.src, ent.poster, ent.badge, ent.cls, idx);
    tabs.appendChild(b);
  });

  let statsHtml = `<code>e0=${r.e0.toFixed(1)}%</code> · <code><b>v2=${r.v2.toFixed(1)}%</b></code> · <code>v31s2=${r.v31s2.toFixed(1)}%</code> · <code>v31pl=${r.v31pl.toFixed(1)}%</code> · Δv2=${fmtDelta(r.dv2)} · Δs2=${fmtDelta(r.ds2)}`;
  if (r.in_s20) {
    statsHtml += `<br/>Stress: <code>L2=${r.l2_v31.toFixed(1)}%</code> · <code>L4=${r.l4_v31.toFixed(1)}%</code> · <code>Decel+L4: v31 <b>${r.a4n_v31.toFixed(1)}%</b> vs LAAS ${r.a4n_laa.toFixed(1)}%</code>`;
  }
  document.getElementById("modalStats").innerHTML = statsHtml;
  document.getElementById("videoModal").classList.add("open");
  const first = entries[0];
  setModalSource(first.src, first.poster, first.badge, first.cls, 0);
}

function closeVideoModal() {
  const modal = document.getElementById("videoModal");
  const vid = document.getElementById("modalVideo");
  vid.pause();
  vid.removeAttribute("src");
  vid.load();
  modal.classList.remove("open");
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape") closeVideoModal();
});

function renderG13() {
  const q = document.getElementById("g13Search").value.toLowerCase();
  const mode = document.getElementById("g13Sort").value;
  let rows = G13_ROWS.filter(r => r.task.toLowerCase().includes(q));
  const sorters = {
    v2_desc: (a, b) => b.v2 - a.v2,
    v2_asc: (a, b) => a.v2 - b.v2,
    dv2_desc: (a, b) => b.dv2 - a.dv2,
    ds2_asc: (a, b) => a.ds2 - b.ds2,
    ds2_desc: (a, b) => b.ds2 - a.ds2,
  };
  rows.sort(sorters[mode]);
  document.getElementById("g13Body").innerHTML = rows.map(r =>
    `<tr><td><b>${escHtml(r.task)}</b></td><td><button type="button" class="play-btn" onclick="openVideoModal('${escHtml(r.task)}')">&#9654; Xem</button></td>` +
    `<td>${r.e0.toFixed(1)}</td><td><b>${r.v2.toFixed(1)}</b></td><td>${r.v31s2.toFixed(1)}</td><td>${r.v31pl.toFixed(1)}</td>` +
    `<td>${fmtDelta(r.dv2)}</td><td>${fmtDelta(r.ds2)}</td><td>${r.ef_v2}</td><td>${r.to_v2}</td><td>${r.steps_ok.toFixed(1)}</td></tr>`
  ).join("");
}
function renderStress() {
  const q = document.getElementById("stressSearch").value.toLowerCase();
  const rows = STRESS_ROWS.filter(r => r.task.toLowerCase().includes(q));
  document.getElementById("stressBody").innerHTML = rows.map(r =>
    `<tr><td><b>${escHtml(r.task)}</b></td><td><button type="button" class="play-btn" onclick="openVideoModal('${escHtml(r.task)}')">&#9654; Xem</button></td>` +
    `<td>${r.l0_v2.toFixed(1)}</td><td>${r.l0_v31.toFixed(1)}</td>` +
    `<td><b>${r.l2_v31.toFixed(1)}</b></td><td>${r.l2_asy.toFixed(1)}</td><td>${r.l2_laa.toFixed(1)}</td>` +
    `<td><b>${r.l4_v31.toFixed(1)}</b></td><td>${r.l4_asy.toFixed(1)}</td><td>${r.l4_laa.toFixed(1)}</td>` +
    `<td>${r.ac_v31.toFixed(1)}</td><td>${r.ac_v2.toFixed(1)}</td>` +
    `<td style="background:#ecfdf5"><b>${r.a4n_v31.toFixed(1)}</b></td><td>${r.a4n_laa.toFixed(1)}</td>` +
    `<td>${r.a4p_v31.toFixed(1)}</td><td>${r.a4p_laa.toFixed(1)}</td></tr>`
  ).join("");
}
renderGallery();
renderG13();
renderStress();
</script>
</body>
</html>
"""
    filled = (
        template.replace("__TOTAL_EPS__", f"{total_eps:,}")
        .replace("__V2_G13__", f"{g13['v2']['summary']['pct']:.2f}")
        .replace("__E0_G13__", f"{g13['e0']['summary']['pct']:.2f}")
        .replace("__V31S2_G13__", f"{g13['v31s2']['summary']['pct']:.2f}")
        .replace("__V31PL_G13__", f"{g13['v31pl']['summary']['pct']:.2f}")
        .replace("__L2_V31__", f"{stress['v31s2_lat2']['summary']['pct']:.2f}")
        .replace("__L2_ASY__", f"{stress['v2_async_lat2']['summary']['pct']:.2f}")
        .replace("__A4_V31__", f"{stress['v31s2_accel_lat4']['summary']['pct']:.2f}")
        .replace("__A4_LAA__", f"{stress['v2_laas_accel_lat4']['summary']['pct']:.2f}")
        .replace("__PREDISP_HTML__", predisp_html)
        .replace("__STRESS_ROWS__", stress_rows_html)
        .replace("__TEL_ROWS__", tel_rows_html)
        .replace("__CASES_CALLOUT__", cases_callout_html)
        .replace("__SHOWCASE_CARDS__", "\n".join(showcase_cards))
        .replace("__G13_JSON__", json.dumps(js_g13_rows))
        .replace("__STRESS_JSON__", json.dumps(js_stress_rows))
        .replace("__GALLERY_JSON__", json.dumps(js_video_gallery))
    )
    cleaned_html = "\n".join(line.rstrip(" \t") for line in filled.splitlines()) + "\n"
    (HERE / "index.html").write_text(cleaned_html)


def main() -> None:
    """Entry point for collecting metrics, extracting media, plotting, and building HTML."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-videos", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data = collect_all_data()
    videos = extract_expert_videos(data["all_tasks"], force=args.force_videos)
    data["videos"] = videos
    (DATA_DIR / "report_data.json").write_text(json.dumps(data, indent=2))
    make_plots(data)
    render_html(data, videos)
    print(f"Built report at {HERE / 'index.html'}")


if __name__ == "__main__":
    main()
