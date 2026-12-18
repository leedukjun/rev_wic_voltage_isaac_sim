#!/usr/bin/env python3
"""Generate `docs/ANALYSIS_REPORT.md` strictly from actual benchmark JSON artifacts on disk."""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import (
    BOOM_INSULATION_DRY_OHM,
    BOOM_INSULATION_WET_OHM,
    BUCKET_CENTER_XY,
    BUCKET_FLOOR_Z,
    BUCKET_SIZE_XYZ,
    CLAMP_TARGET_POS,
    CLAMP_TORQUE_NOMINAL_NM,
    CONDUCTOR_YZ,
    FEEDER_UPSTREAM_KM,
    FIELD_MAP_PATH,
    MAD_IEEE516_22KV_M,
    MAD_QCVN_22KV_M,
    MAD_QCVN_NO_BARRIER_22KV_M,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    ROBOT_BASE_POS,
    SUBSTATION_SSC_VA,
    TOOL_LENGTH_M,
    V_LL_RMS_V,
    V_PHASE_RMS_V,
)
from hv22kv.electrical.circuit_grid import CircuitInput, FaultType, Feeder22kVSimulator
from hv22kv.electrical.electric_field import (
    CSM3DElectricFieldSolver,
    FieldMap3D,
    breakdown_strength_kv_m,
    peek_corona_onset_kv_m,
)


def _fmt_dur(st: Dict[str, Any]) -> str:
    if st.get("dur_ok_mean_s") is None:
        return "n/a"
    return f"{st['dur_ok_mean_s']:.2f} ± {st['dur_ok_std_s']:.2f}"


def _video_sync_status(expected_rev: str) -> str:
    diags = sorted(glob.glob(os.path.join(OUTPUTS_DIR, "logs", "isaac_*_diag.json")))
    if not diags:
        return "Chưa có video Isaac Sim (`outputs/logs/isaac_*_diag.json` trống)."
    revs = set()
    for p in diags:
        try:
            with open(p, "r", encoding="utf-8") as f:
                revs.add(str(json.load(f).get("git_rev", "pre-stamp (cũ)")))
        except Exception:
            revs.add("unreadable")
    if revs == {expected_rev} and not expected_rev.endswith("-dirty"):
        return f"Khớp cùng commit `{expected_rev}` ({len(diags)} video)."
    return (
        f"**CẢNH BÁO — VIDEO CŨ HƠN BÁO CÁO:** `isaac_*_diag.json` ({len(diags)} file) "
        f"có `git_rev = {', '.join(sorted(revs))}`, trong khi benchmark này chạy trên `{expected_rev}`. "
        f"Cần chạy lại Brev GPU để quay lại 4 video từ cùng bản code."
    )


def main() -> None:
    summary_path = os.path.join(OUTPUTS_DIR, "logs", "benchmark_summary.json")
    ms_path = os.path.join(OUTPUTS_DIR, "logs", "benchmark_multiseed.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        rows: List[Dict[str, Any]] = json.load(f)
    with open(ms_path, "r", encoding="utf-8") as f:
        ms: Dict[str, Any] = json.load(f)

    meta = ms["metadata"]
    agg = ms["aggregate"]
    paired = ms["paired"]
    rslip = ms["random_slips"]

    rev_tag = f"{meta['git_rev']}{'-dirty' if meta['git_dirty'] else ''}"
    video_note = _video_sync_status(rev_tag)

    main_rows = [r for r in rows if r.get("tag") == "main"]
    stress_rows = {r["tag"]: r for r in rows if r.get("tag") != "main"}
    ok_count = sum(1 for r in main_rows if r["success"])
    mad_total = sum(int(r["mad_violation_steps"]) for r in main_rows)
    pass_1m_total = sum(1 for r in main_rows if r.get("pass_qcvn_t1_1_1m"))
    min_shell_all = min(float(r["min_metal_phase_m"]) for r in main_rows)
    min_ctr_all = min(float(r["min_metal_center_phase_m"]) for r in main_rows)
    max_tau_all = max(float(r["max_torque_ratio"]) for r in main_rows)
    max_ew_clamp = max(float(r["max_e_wrist_kv_m"]) for r in main_rows if r["task"] == "clamp_install")
    max_ew_fco = max(float(r["max_e_wrist_kv_m"]) for r in main_rows if r["task"] != "clamp_install")
    min_self_all = min(float(r["min_self_bucket_clr_m"]) for r in main_rows)

    sc = {}
    for ft in (FaultType.SLG_C, FaultType.LL_BC, FaultType.LLL):
        sim = Feeder22kVSimulator()
        st = sim.step(CircuitInput(dt=0.01, fault_type=ft, fault_resistance_ohm=0.05))
        sc[ft.value] = (st.i_fault_a, min(st.v_phase_rms_kv))

    csm = CSM3DElectricFieldSolver(include_grounded_structure=True)
    fmap = FieldMap3D.load(FIELD_MAP_PATH)
    e_base = float(fmap.query_e_rms(np.array(ROBOT_BASE_POS)))
    d_ab = math.hypot(CONDUCTOR_YZ["A"][0] - CONDUCTOR_YZ["B"][0], CONDUCTOR_YZ["A"][1] - CONDUCTOR_YZ["B"][1])
    d_ac = abs(CONDUCTOR_YZ["A"][0] - CONDUCTOR_YZ["C"][0])
    rim_top = BUCKET_FLOOR_Z + BUCKET_SIZE_XYZ[2]

    # Multi-seed summary table (720 runs)
    ms_lines = [
        "| Mạng | Vai trò | Chế độ | Đạt | Thời gian lượt đạt (s) | Vỏ→Pha min (m) | Thấp nhất (m) | Tâm→Pha min (m) | Loop delay (ms) | Hệ số tốc độ | $\\beta$ FSM | Bước giữ WD | Vi phạm 0.60 m |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    net_roles = {
        "5g_embb_rural": "5G công cộng (**chính**)",
        "4g_lte": "4G LTE (**đối chứng**)",
        "5g_urllc": "5G riêng (tham chiếu trần)",
        "ideal": "Lý tưởng (tham chiếu)",
    }
    mode_labels = {"teleop_only": "Lái tay (`teleop_only`)", "shared_autonomy": "Hỗ trợ FSM (`shared_autonomy`)"}
    for net in ("5g_embb_rural", "4g_lte", "5g_urllc", "ideal"):
        for mode in ("teleop_only", "shared_autonomy"):
            st = agg[net][mode]
            ms_lines.append(
                f"| `{net}` | {net_roles[net]} | {mode_labels[mode]} | {st['ok']}/{st['n']} | "
                f"{_fmt_dur(st)} | {st['shell_min_mean_m']:.4f} ± {st['shell_min_std_m']:.4f} | "
                f"{st['shell_min_worst_m']:.3f} | {st['center_min_mean_m']:.4f} | "
                f"{st['loop_delay_mean_ms']:.1f} | {st['speed_cap_mean']:.2f} | "
                f"{st['beta_mean']:.2f} | {st['watchdog_holds_total']} | {st['mad_viol_runs']} |"
            )

    p_tel = paired["5g_public_vs_4g_lte_teleop"]
    p_sh = paired["5g_public_vs_4g_lte_shared"]

    # Canonical 36-row table (seed=42)
    canon_lines = [
        "| Tác vụ | Mạng | Chế độ | Đạt | Thời gian (s) | Vỏ→Pha (m) | Tâm→Pha (m) | Hồ quang (J) | RTT (ms) | Tuổi video (ms) | $\\beta$ FSM | Bước giữ WD | Vi phạm 0.60 m | Đạt 1.00 m |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in main_rows:
        arc = r["clamp_arc_j"] if r["task"] == "clamp_install" else r["fco_arc_j"]
        canon_lines.append(
            f"| `{r['task']}` | `{r['network']}` | `{r['mode']}` | {'Đạt' if r['success'] else 'Lỗi'} | "
            f"{r['duration_s']:.2f} | {r['min_metal_phase_m']:.3f} | {r['min_metal_center_phase_m']:.3f} | "
            f"{arc:.1f} | {r['mean_rtt_ms']:.1f} | {r['mean_video_age_ms']:.0f} | "
            f"{r['mean_beta']:.2f} | {r['watchdog_hold_steps']} | {r['mad_violation_steps']} | "
            f"{'Có' if r['pass_qcvn_t1_1_1m'] else 'Không'} |"
        )

    # Stress test table
    stress_desc = {
        "slip_cbf_off": "Trượt tay 4G LTE, **tắt CBF**",
        "slip_cbf_on": "Trượt tay 4G LTE, lái tay + **bật CBF**",
        "slip_5g_cbf_on": "Trượt tay mạnh 5G công cộng gần Pha C + **bật CBF**",
        "slip_shared": "Trượt tay 4G LTE, hỗ trợ FSM + **bật CBF**",
        "wet_boom_trip": f"Cần gầu FRP ẩm (`{BOOM_INSULATION_WET_OHM*1e-6:.0f} MΩ` vs `{BOOM_INSULATION_DRY_OHM*1e-6:.0f} MΩ`)",
        "link_loss_hold": "Mất sóng hoàn toàn 2.0 s (`1.5–3.5 s`) trên 5G công cộng, `shared_autonomy`",
    }
    stress_lines = [
        "| Kịch bản | Điều kiện | Đạt | E-STOP | Vỏ→Pha min (m) | Bước vi phạm 0.60 m | CBF can thiệp | Bước giữ WD | Ghi chú |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for tag, desc in stress_desc.items():
        sr = stress_rows[tag]
        note = ""
        if tag == "wet_boom_trip":
            note = f"Dòng rò max `{sr['max_leakage_ua']:.1f} µA`"
        elif tag == "link_loss_hold":
            note = f"Dịch chuyển đầu sào lúc mất sóng: `{sr['blackout_disp_mm']:.2f} mm`"
        elif tag == "slip_cbf_off":
            note = "Tính là **thất bại** do vi phạm MAD vỏ ngoài"
        stress_lines.append(
            f"| `{tag}` | {desc} | {'Có' if sr['success'] else 'Không'} | "
            f"{sr['estop_reason'] if sr['estop'] else 'Không'} | {sr['min_metal_phase_m']:.3f} | "
            f"{sr['mad_violation_steps']} | {sr['cbf_interventions']} | {sr['watchdog_hold_steps']} | {note} |"
        )

    sionna_status = (
        f"Đang dùng **`{meta['sionna_lut_backend']}`** (đường cong sigmoid giải tích, **chưa chạy** NVIDIA Sionna GPU)."
        if "fallback" in meta["sionna_lut_backend"]
        else f"Đã hiệu chỉnh bằng **`{meta['sionna_lut_backend']}`**."
    )
    fem_status = (
        f"Đang dùng **`{meta['field_map_source']}`** (CSM 3D Python). File dự án Gmsh/Elmer trong `data/elmer/` đã xuất, "
        f"nhưng gói `elmerfem-csc` không có sẵn trên Ubuntu 22.04 của Brev nên **chưa chạy Elmer FEM**."
        if "csm" in meta["field_map_source"].lower()
        else f"Đã dùng kết quả từ **`{meta['field_map_source']}`**."
    )

    report = f"""# Báo cáo phân tích kỹ thuật — Đồng mô phỏng 1:1 robot sửa chữa điện nóng 22 kV

> *Sinh tự động lúc `{meta['generated_utc']}` từ bản code `{rev_tag}` (`outputs/logs/benchmark_summary.json` và `outputs/logs/benchmark_multiseed.json`).*
> *Trạng thái đồng bộ video Isaac Sim:* {video_note}

---

## 1. Trạng thái thực thi thực tế của từng công nghệ

Bảng dưới phân biệt rõ phần **đang chạy thật trong số liệu báo cáo** với phần **chỉ hiển thị/phát lại** hoặc **chưa chạy**:

| Thành phần | Trạng thái | Mô tả trung thực |
| :--- | :--- | :--- |
| Đồng mô phỏng 4 lớp (Python 100–120 Hz) | **Đang chạy thật** | Nguồn sinh toàn bộ số liệu benchmark, quỹ đạo khớp `q0..q5`, CBF, mạng và mạch điện. |
| Bộ hỗ trợ cục bộ (`shared_autonomy`) | **Luật viết tay (FSM)** | Máy trạng thái hữu hạn (FSM) + điều khiển tỉ lệ khớp hệ số `K = {meta['matched_tracking_gain_p']:.1f}` với người lái. **Không phải AI học sâu.** |
| Hàng rao an toàn điện CBF | **Đang chạy thật** | Chiếu Dykstra lên nửa không gian cho **vỏ kim loại ngoài** (9 capsule UR10e + trụ đỡ), chặn thêm bước rời rạc nếu vượt ngưỡng. |
| Kiểm tra tự va chạm & gầu/trụ 3D | **Đang chạy thật** | Mô hình capsule 3D theo offset thật của UR10e (`+0.176 m`, `+0.039 m`, `+0.174 m`) + AABB gầu FRP; bộ chọn nhánh IK khuỷu hướng lên. |
| Điện trường 22 kV | **CSM 3D** | {fem_status} |
| Mạch lưới 22 kV & hồ quang | **Phasor/Sequence Python** | Tính dòng pha, ngắn mạch 1LG/LL/LLL, rơ-le 50/51, năng lượng hồ quang Ralph Lee. File `data/modelica/HV22kVFeeder.mo` chỉ mới xuất mã, **`omc` chưa chạy / chưa ghép FMU**. |
| Kênh mạng 5G NR / 4G LTE | **Mô hình xấp xỉ** | Gilbert-Elliott fading + HARQ + hàng đợi FIFO dùng chung cho telemetry và luồng video uplink `{meta['video_stream_fps']:.0f} fps`. {sionna_status} |
| **NVIDIA Isaac Sim 6.2 / Isaac Lab v3.0.0 GA** | **Chỉ phát lại 3D (replay)** | Phát lại quỹ đạo 6 khớp do Python tính bằng bộ điều khiển PhysX PD + velocity feedforward và render RTX Path Tracing. Không chạy vòng điều khiển kín hay lập kế hoạch trực tuyến trong Isaac. |
| **PPO (rsl-rl v5)** | **Chưa sử dụng** | Ở lần thử trước đạt **0% thành công sau 200 vòng** và **không được nạp** vào robot. |

---

## 2. Quy chuẩn khoảng cách an toàn điện (`QCVN 25:2025/BCT`) & cách đo tới vỏ kim loại

* **Chuẩn áp dụng:** **QCVN 25:2025/BCT** (ban hành kèm Thông tư 41/2025/TT-BCT, hiệu lực từ 08/08/2025, thay thế **QCVN 01:2020/BCT**).
* *Sửa sai sót bản cũ:* Mốc `0.70 m` dùng trước đây là của cấp **trên 1–15 kV** (không phải 22 kV), và code cũ chỉ đo tới **tâm khớp** (bỏ qua bán kính vỏ kim loại `50–92 mm` của UR10e).
* Với cấp **22 kV** (nhóm trên `15–35 kV`):
  * **Bảng 1.1 (không có rào chắn tạm thời):** **`{MAD_QCVN_NO_BARRIER_22KV_M:.2f} m`**.
  * **Bảng 1.2 (có rào chắn tạm thời):** **`0.60 m`**.
  * **Bảng 1.3 (làm việc có điện `> 1–35 kV`, khoảng cách tối thiểu tới phần có điện xung quanh chưa bọc cách điện):** **`{MAD_QCVN_22KV_M:.2f} m`** *(tham chiếu thêm IEEE Std 516-2021: `{MAD_IEEE516_22KV_M:.2f} m`)*.
* **Ngưỡng kiểm tra chính trong mô phỏng:** **`{MAD_QCVN_22KV_M:.2f} m` (Bảng 1.3)** đo từ **bề mặt vỏ kim loại ngoài** của UR10e tới bề mặt dây pha/FCO/cột/xà. Mọi lượt có **$\\ge 1$ bước vi phạm `< 0.60 m`** hoặc **tự va chạm cơ khí** đều bị tính là **thất bại (`success = False`)**.
* **Lưu ý pháp lý/kỹ thuật quan trọng:** Việc áp dụng mốc `0.60 m` (Bảng 1.3) cho tay máy robot thao tác bằng sào cách điện FRP `{TOOL_LENGTH_M:.2f} m` (IEC 60855-1) **cần kỹ sư an toàn điện có chứng chỉ xác nhận**. Với sào `{TOOL_LENGTH_M:.2f} m` hiện tại, khoảng cách vỏ→pha thực tế nằm quanh **`{min_shell_all:.3f}–0.76 m`** (đạt `0.60 m` Bảng 1.3 với dư ~14 cm, **nhưng `{pass_1m_total}/{len(main_rows)}` đạt mốc `1.00 m` Bảng 1.1**). Nếu đơn vị quản lý lưới bắt buộc mốc `1.00 m`, cần tăng chiều dài sào lên `≥ 1.10 m` (cộng tầm với tay máy tương ứng) hoặc bọc ống/rào chắn cách điện tạm thời.

---

## 3. Cấu hình hình học 1:1 & mô hình mạng/người lái công bằng

### 3.1. Thông số robot & gầu nâng (bản hiện tại)
* **UR10e** (tầm với `1.30 m`, mô-men khớp `[330, 330, 150, 56, 56, 56] N·m`; loại PAROL6 vì tầm với `~0.40 m` không đủ cho cột 22 kV $d_{{AB}} = {d_ab:.2f}\\text{{ m}}$, $d_{{AC}} = {d_ac:.2f}\\text{{ m}}$). Tỉ lệ mô-men lớn nhất trong 36 lượt chuẩn: **`{max_tau_all * 100:.1f}%`** (kể cả lúc siết kẹp `{CLAMP_TORQUE_NOMINAL_NM:.0f} N·m`).
* **Vị trí đế UR10e:** `ROBOT_BASE_POS = {ROBOT_BASE_POS} m`, **tâm gầu:** `{BUCKET_CENTER_XY} m`, **sàn gầu:** `{BUCKET_FLOOR_Z:.2f} m` (đỉnh vành `{rim_top:.2f} m`). Bộ chọn nhánh IK ép tư thế **khuỷu hướng lên** (`|q2| ≤ 145°`) và chặn va chạm theo từng bước; khoảng hở capsule nhỏ nhất toàn bộ 36 lượt chuẩn là **`{min_self_all * 1000:.1f} mm`** (không tự va chạm, không chạm trụ/gầu).
* **Vị trí kẹp hotline Pha C:** `{CLAMP_TARGET_POS} m`; **sào FRP:** `{TOOL_LENGTH_M:.2f} m`.

### 3.2. Sửa các sai lệch trong benchmark 5G & năng lượng hồ quang
* **Cân bằng hệ số phản ứng:** Cả `NoisyHumanOperator` và `AutonomousTaskPlanner` (kẹp lẫn FCO) đều dùng chung `K = {meta['matched_tracking_gain_p']:.1f}` và tốc độ siết `{meta['matched_torque_rate_nm_s']:.1f} N·m/s` (trước đây FSM là `3.2/4.2` và `18.0`, còn người lái là `2.6` và `16.0`). **Con số "giảm hồ quang 29.9%" ở bản báo cáo cũ đã bị gỡ bỏ** vì đó là hệ quả trực tiếp của việc đặt hệ số FSM cao hơn người lái.
* **Thời gian phản xạ người lái & luồng video uplink:** Người lái có độ trễ phản xạ thị giác–vận động **`{meta['human_reaction_time_s']*1000:.0f} ms`** + lọc cơ–thần kinh `60 ms`, quan sát khung hình video `{meta['video_stream_fps']:.0f} fps` (~`12 Mbps` trung bình, I-frame `120 KB`, P-frame `40 KB`, codec `{meta['video_codec_delay_ms']:.0f} ms`) truyền chung hàng đợi FIFO uplink với gói trạng thái `256 B`.
* **Giới hạn tốc độ theo độ trễ & dừng hẳn khi mất sóng:** Trong cả `teleop_only` và `shared_autonomy`, tốc độ tịnh tiến bị giới hạn bởi $v_{{\\text{{cap}}}} = {meta['blind_travel_budget_m']*1000:.0f}\\text{{ mm}} / L_{{\\text{{loop}}}}$ (giữ quãng đường di chuyển "mù" giữa hai khung hình/lệnh luôn có chặn trên). Hệ số phân quyền $\\beta \\in [0.15, 0.70]$ **không còn tăng theo độ trễ mạng**; khi watchdog lệnh hoặc video (`> 450 ms`) kích hoạt, robot **dừng hẳn (`v = 0`, `beta = 0`)** thay vì tiếp tục chạy 92% như bản cũ.
* *Ghi chú phạm vi:* Lợi thế thời gian của 5G công cộng so với 4G trong mục 4 phản ánh trực tiếp **luật giảm tốc an toàn theo độ trễ** và **tắc nghẽn hàng đợi video uplink** trong mô hình; đây không phải kết quả đo đạc RF thực địa.

---

## 4. Kết quả định lượng nhiều seed ({meta['n_multiseed_runs']} lượt = {meta['n_seeds']} seed × 3 tác vụ × 4 mạng × 2 chế độ từ xa)

So sánh chính là **5G công cộng (`5g_embb_rural`)** với **4G LTE (`4g_lte`)**; `5g_urllc` (5G riêng) và `ideal` chỉ là mốc tham chiếu trần vì không thể mặc định có mạng 5G riêng ngoài hiện trường.

{chr(10).join(ms_lines)}

### So sánh ghép cặp (`5g_embb_rural` vs `4g_lte`, {p_tel['pairs_total']} cặp = 3 tác vụ × {meta['n_seeds']} seed)
* **Lái tay (`teleop_only`):**
  * 5G công cộng nhanh hơn 4G ở **`{p_tel['5g_embb_rural_faster_count']}/{p_tel['pairs_both_ok']}`** cặp cùng đạt (tiết kiệm trung bình **`{p_tel['mean_time_saved_s']:.2f} s`**).
  * 4G áp sát dây (vỏ kim loại gần Pha hơn) so với 5G công cộng ở **`{p_tel['4g_lte_closer_to_wire_count']}/{p_tel['pairs_total']}`** cặp (chênh lệch khoảng hở vỏ trung bình **`{p_tel['mean_extra_shell_margin_mm']:.1f} mm`**).
* **Hỗ trợ FSM (`shared_autonomy`):**
  * 5G công cộng nhanh hơn 4G ở **`{p_sh['5g_embb_rural_faster_count']}/{p_sh['pairs_both_ok']}`** cặp cùng đạt (tiết kiệm trung bình **`{p_sh['mean_time_saved_s']:.2f} s`**).
  * 4G áp sát dây hơn 5G công cộng ở **`{p_sh['4g_lte_closer_to_wire_count']}/{p_sh['pairs_total']}`** cặp (chênh lệch trung bình **`{p_sh['mean_extra_shell_margin_mm']:.1f} mm`**).
* **Năng lượng hồ quang:** Với hệ số cân bằng `K = {meta['matched_tracking_gain_p']:.1f}`, trên 5G công cộng trung bình `teleop_only` đạt `{agg['5g_embb_rural']['teleop_only']['arc_mean_j']:.1f} J` và `shared_autonomy` đạt `{agg['5g_embb_rural']['shared_autonomy']['arc_mean_j']:.1f} J`; trên 4G LTE là `{agg['4g_lte']['teleop_only']['arc_mean_j']:.1f} J` và `{agg['4g_lte']['shared_autonomy']['arc_mean_j']:.1f} J` (4G cao hơn chủ yếu do tốc độ bị giảm khi kéo mở FCO). Không đưa ra kết luận `shared_autonomy` tự giảm hồ quang so với lái tay.

---

## 5. Kết quả chi tiết 36 kịch bản chuẩn (`seed = 42`, kèm `autonomous_only` cục bộ)

* **Tỉ lệ đạt (ngưỡng vỏ ngoài `0.60 m`, không tự va chạm):** **`{ok_count}/{len(main_rows)}`**.
* **Tổng bước vi phạm `< 0.60 m`:** **`{mad_total}`** | **Đạt mốc `1.00 m` (Bảng 1.1):** **`{pass_1m_total}/{len(main_rows)}`**.
* **Khoảng cách vỏ→pha nhỏ nhất:** **`{min_shell_all:.3f} m`** (tương ứng tâm→pha **`{min_ctr_all:.3f} m`**).

{chr(10).join(canon_lines)}

---

## 6. Kiểm thử Stress Test an toàn điện & mất sóng

### 6.1. 6 kịch bản tất định (`seed = 42`)
{chr(10).join(stress_lines)}

### 6.2. {rslip['n']} lượt trượt tay ngẫu nhiên (lái tay, bật CBF vỏ ngoài, 5G công cộng & 4G LTE)
* Số lượt vi phạm vỏ ngoài **`< 0.60 m` (QCVN 25 Bảng 1.3):** **`{rslip['breaches_below_0_60m_shell']}/{rslip['n']}`**.
* Số lượt xuống dưới `0.70 m` vỏ ngoài (tham chiếu): **`{rslip['below_0_70m_shell_ref']}/{rslip['n']}`**.
* Khoảng cách vỏ→pha nhỏ nhất trong cả {rslip['n']} lượt: **`{rslip['worst_shell_phase_m']:.3f} m`** | Số lượt CBF kích hoạt: **`{rslip['runs_with_cbf_active']}/{rslip['n']}`** | Số lượt tự va chạm: **`{rslip['self_collision_runs']}/{rslip['n']}`**.

---

## 7. Điện trường CSM 3D & dòng ngắn mạch lý thuyết

* Điện áp lưới: $V_{{LL}} = {V_LL_RMS_V*1e-3:.0f}\\text{{ kV}}$ ($V_\\phi = {V_PHASE_RMS_V*1e-3:.3f}\\text{{ kV}}$ RMS). Sai số biên RMS của CSM 3D: **`{csm.boundary_rms_error_v:.1f} V`** (`{100.0 * csm.boundary_rms_error_v / V_PHASE_RMS_V:.2f}%`).
* Ngưỡng vầng quang Peek (ACSR-120/19, $m_0 = 0.82$, $32^\\circ\\text{{C}}$): **`{peek_corona_onset_kv_m():.1f} kV/m` RMS**; đánh thủng hiệu chỉnh ($32^\\circ\\text{{C}}$, `75% RH`): **`{breakdown_strength_kv_m():.1f} kV/m` RMS**.
* $E_{{\\text{{rms}}}}$ nền tại đế UR10e: **`{e_base:.2f} kV/m`**; cực đại tại cổ tay (đã nhân hệ số khuếch đại): **`{max_ew_clamp:.1f} kV/m`** (kẹp hotline) và **`{max_ew_fco:.1f} kV/m`** (FCO).

| Dạng sự cố (cách trạm {SUBSTATION_SSC_VA*1e-6:.0f} MVA `{FEEDER_UPSTREAM_KM:.1f} km`, $R_f = 0.05\\ \\Omega$) | $I_{{sc}}$ (A RMS) | $V_\\phi$ min tại cột (kV RMS) | Bảo vệ tác động |
| :--- | :---: | :---: | :--- |
| 1 pha C chạm đất (`SLG_C`) | **{sc['slg_c'][0]:,.0f} A** | {sc['slg_c'][1]:.2f} kV | Cắt nhanh `50` (`> 2000 A`, mở sau `80 ms`) |
| Ngắn mạch 2 pha (`LL_BC`) | **{sc['ll_bc'][0]:,.0f} A** | {sc['ll_bc'][1]:.2f} kV | Cắt nhanh `50` (`80 ms`) |
| Ngắn mạch 3 pha (`LLL`) | **{sc['lll'][0]:,.0f} A** | {sc['lll'][1]:.2f} kV | Cắt nhanh `50` (`80 ms`) |
"""
    out_md = os.path.join(PROJECT_ROOT, "docs", "ANALYSIS_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[Report] Generated {out_md} ({os.path.getsize(out_md):,} bytes)")


if __name__ == "__main__":
    main()
