# Báo cáo phân tích kỹ thuật — Đồng mô phỏng 1:1 robot sửa chữa điện nóng 22 kV

> *Sinh tự động lúc `2026-12-18T07:44:51Z` từ bản code `805ea2a-dirty` (`outputs/logs/benchmark_summary.json` và `outputs/logs/benchmark_multiseed.json`).*
> *Trạng thái đồng bộ video Isaac Sim:* **CẢNH BÁO — VIDEO CŨ HƠN BÁO CÁO:** `isaac_*_diag.json` (4 file) có `git_rev = pre-stamp (cũ)`, trong khi benchmark này chạy trên `805ea2a-dirty`. Cần chạy lại Brev GPU để quay lại 4 video từ cùng bản code.

---

## 1. Trạng thái thực thi thực tế của từng công nghệ

Bảng dưới phân biệt rõ phần **đang chạy thật trong số liệu báo cáo** với phần **chỉ hiển thị/phát lại** hoặc **chưa chạy**:

| Thành phần | Trạng thái | Mô tả trung thực |
| :--- | :--- | :--- |
| Đồng mô phỏng 4 lớp (Python 100–120 Hz) | **Đang chạy thật** | Nguồn sinh toàn bộ số liệu benchmark, quỹ đạo khớp `q0..q5`, CBF, mạng và mạch điện. |
| Bộ hỗ trợ cục bộ (`shared_autonomy`) | **Luật viết tay (FSM)** | Máy trạng thái hữu hạn (FSM) + điều khiển tỉ lệ khớp hệ số `K = 2.6` với người lái. **Không phải AI học sâu.** |
| Hàng rao an toàn điện CBF | **Đang chạy thật** | Chiếu Dykstra lên nửa không gian cho **vỏ kim loại ngoài** (9 capsule UR10e + trụ đỡ), chặn thêm bước rời rạc nếu vượt ngưỡng. |
| Kiểm tra tự va chạm & gầu/trụ 3D | **Đang chạy thật** | Mô hình capsule 3D theo offset thật của UR10e (`+0.176 m`, `+0.039 m`, `+0.174 m`) + AABB gầu FRP; bộ chọn nhánh IK khuỷu hướng lên. |
| Điện trường 22 kV | **CSM 3D** | Đang dùng **`csm_3d_22kv`** (CSM 3D Python). File dự án Gmsh/Elmer trong `data/elmer/` đã xuất, nhưng gói `elmerfem-csc` không có sẵn trên Ubuntu 22.04 của Brev nên **chưa chạy Elmer FEM**. |
| Mạch lưới 22 kV & hồ quang | **Phasor/Sequence Python** | Tính dòng pha, ngắn mạch 1LG/LL/LLL, rơ-le 50/51, năng lượng hồ quang Ralph Lee. File `data/modelica/HV22kVFeeder.mo` chỉ mới xuất mã, **`omc` chưa chạy / chưa ghép FMU**. |
| Kênh mạng 5G NR / 4G LTE | **Mô hình xấp xỉ** | Gilbert-Elliott fading + HARQ + hàng đợi FIFO dùng chung cho telemetry và luồng video uplink `30 fps`. Đang dùng **`analytical_ldpc_fallback`** (đường cong sigmoid giải tích, **chưa chạy** NVIDIA Sionna GPU). |
| **NVIDIA Isaac Sim 6.2 / Isaac Lab v3.0.0 GA** | **Chỉ phát lại 3D (replay)** | Phát lại quỹ đạo 6 khớp do Python tính bằng bộ điều khiển PhysX PD + velocity feedforward và render RTX Path Tracing. Không chạy vòng điều khiển kín hay lập kế hoạch trực tuyến trong Isaac. |
| **PPO (rsl-rl v5)** | **Chưa sử dụng** | Ở lần thử trước đạt **0% thành công sau 200 vòng** và **không được nạp** vào robot. |

---

## 2. Quy chuẩn khoảng cách an toàn điện (`QCVN 25:2025/BCT`) & cách đo tới vỏ kim loại

* **Chuẩn áp dụng:** **QCVN 25:2025/BCT** (ban hành kèm Thông tư 41/2025/TT-BCT, hiệu lực từ 08/08/2025, thay thế **QCVN 01:2020/BCT**).
* *Sửa sai sót bản cũ:* Mốc `0.70 m` dùng trước đây là của cấp **trên 1–15 kV** (không phải 22 kV), và code cũ chỉ đo tới **tâm khớp** (bỏ qua bán kính vỏ kim loại `50–92 mm` của UR10e).
* Với cấp **22 kV** (nhóm trên `15–35 kV`):
  * **Bảng 1.1 (không có rào chắn tạm thời):** **`1.00 m`**.
  * **Bảng 1.2 (có rào chắn tạm thời):** **`0.60 m`**.
  * **Bảng 1.3 (làm việc có điện `> 1–35 kV`, khoảng cách tối thiểu tới phần có điện xung quanh chưa bọc cách điện):** **`0.60 m`** *(tham chiếu thêm IEEE Std 516-2021: `0.65 m`)*.
* **Ngưỡng kiểm tra chính trong mô phỏng:** **`0.60 m` (Bảng 1.3)** đo từ **bề mặt vỏ kim loại ngoài** của UR10e tới bề mặt dây pha/FCO/cột/xà. Mọi lượt có **$\ge 1$ bước vi phạm `< 0.60 m`** hoặc **tự va chạm cơ khí** đều bị tính là **thất bại (`success = False`)**.
* **Lưu ý pháp lý/kỹ thuật quan trọng:** Việc áp dụng mốc `0.60 m` (Bảng 1.3) cho tay máy robot thao tác bằng sào cách điện FRP `0.82 m` (IEC 60855-1) **cần kỹ sư an toàn điện có chứng chỉ xác nhận**. Với sào `0.82 m` hiện tại, khoảng cách vỏ→pha thực tế nằm quanh **`0.713–0.76 m`** (đạt `0.60 m` Bảng 1.3 với dư ~14 cm, **nhưng `0/36` đạt mốc `1.00 m` Bảng 1.1**). Nếu đơn vị quản lý lưới bắt buộc mốc `1.00 m`, cần tăng chiều dài sào lên `≥ 1.10 m` (cộng tầm với tay máy tương ứng) hoặc bọc ống/rào chắn cách điện tạm thời.

---

## 3. Cấu hình hình học 1:1 & mô hình mạng/người lái công bằng

### 3.1. Thông số robot & gầu nâng (bản hiện tại)
* **UR10e** (tầm với `1.30 m`, mô-men khớp `[330, 330, 150, 56, 56, 56] N·m`; loại PAROL6 vì tầm với `~0.40 m` không đủ cho cột 22 kV $d_{AB} = 1.17\text{ m}$, $d_{AC} = 2.20\text{ m}$). Tỉ lệ mô-men lớn nhất trong 36 lượt chuẩn: **`44.6%`** (kể cả lúc siết kẹp `25 N·m`).
* **Vị trí đế UR10e:** `ROBOT_BASE_POS = (1.8, 1.92, 8.75) m`, **tâm gầu:** `(1.94, 2.04) m`, **sàn gầu:** `7.35 m` (đỉnh vành `8.07 m`). Bộ chọn nhánh IK ép tư thế **khuỷu hướng lên** (`|q2| ≤ 145°`) và chặn va chạm theo từng bước; khoảng hở capsule nhỏ nhất toàn bộ 36 lượt chuẩn là **`27.1 mm`** (không tự va chạm, không chạm trụ/gầu).
* **Vị trí kẹp hotline Pha C:** `(1.3, 1.1, 10.1) m`; **sào FRP:** `0.82 m`.

### 3.2. Sửa các sai lệch trong benchmark 5G & năng lượng hồ quang
* **Cân bằng hệ số phản ứng:** Cả `NoisyHumanOperator` và `AutonomousTaskPlanner` (kẹp lẫn FCO) đều dùng chung `K = 2.6` và tốc độ siết `16.0 N·m/s` (trước đây FSM là `3.2/4.2` và `18.0`, còn người lái là `2.6` và `16.0`). **Con số "giảm hồ quang 29.9%" ở bản báo cáo cũ đã bị gỡ bỏ** vì đó là hệ quả trực tiếp của việc đặt hệ số FSM cao hơn người lái.
* **Thời gian phản xạ người lái & luồng video uplink:** Người lái có độ trễ phản xạ thị giác–vận động **`200 ms`** + lọc cơ–thần kinh `60 ms`, quan sát khung hình video `30 fps` (~`12 Mbps` trung bình, I-frame `120 KB`, P-frame `40 KB`, codec `25 ms`) truyền chung hàng đợi FIFO uplink với gói trạng thái `256 B`.
* **Giới hạn tốc độ theo độ trễ & dừng hẳn khi mất sóng:** Trong cả `teleop_only` và `shared_autonomy`, tốc độ tịnh tiến bị giới hạn bởi $v_{\text{cap}} = 25\text{ mm} / L_{\text{loop}}$ (giữ quãng đường di chuyển "mù" giữa hai khung hình/lệnh luôn có chặn trên). Hệ số phân quyền $\beta \in [0.15, 0.70]$ **không còn tăng theo độ trễ mạng**; khi watchdog lệnh hoặc video (`> 450 ms`) kích hoạt, robot **dừng hẳn (`v = 0`, `beta = 0`)** thay vì tiếp tục chạy 92% như bản cũ.
* *Ghi chú phạm vi:* Lợi thế thời gian của 5G công cộng so với 4G trong mục 4 phản ánh trực tiếp **luật giảm tốc an toàn theo độ trễ** và **tắc nghẽn hàng đợi video uplink** trong mô hình; đây không phải kết quả đo đạc RF thực địa.

---

## 4. Kết quả định lượng nhiều seed (720 lượt = 30 seed × 3 tác vụ × 4 mạng × 2 chế độ từ xa)

So sánh chính là **5G công cộng (`5g_embb_rural`)** với **4G LTE (`4g_lte`)**; `5g_urllc` (5G riêng) và `ideal` chỉ là mốc tham chiếu trần vì không thể mặc định có mạng 5G riêng ngoài hiện trường.

| Mạng | Vai trò | Chế độ | Đạt | Thời gian lượt đạt (s) | Vỏ→Pha min (m) | Thấp nhất (m) | Tâm→Pha min (m) | Loop delay (ms) | Hệ số tốc độ | $\beta$ FSM | Bước giữ WD | Vi phạm 0.60 m |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `5g_embb_rural` | 5G công cộng (**chính**) | Lái tay (`teleop_only`) | 87/90 | 6.28 ± 2.56 | 0.7227 ± 0.0135 | 0.687 | 0.7747 | 85.4 | 0.78 | 0.00 | 0 | 0 |
| `5g_embb_rural` | 5G công cộng (**chính**) | Hỗ trợ FSM (`shared_autonomy`) | 88/90 | 5.43 ± 0.13 | 0.7459 ± 0.0067 | 0.737 | 0.8022 | 85.3 | 0.78 | 0.42 | 0 | 0 |
| `4g_lte` | 4G LTE (**đối chứng**) | Lái tay (`teleop_only`) | 87/90 | 10.62 ± 1.39 | 0.7213 ± 0.0098 | 0.694 | 0.7735 | 201.1 | 0.42 | 0.00 | 29 | 0 |
| `4g_lte` | 4G LTE (**đối chứng**) | Hỗ trợ FSM (`shared_autonomy`) | 90/90 | 9.29 ± 0.82 | 0.7436 ± 0.0056 | 0.732 | 0.7998 | 201.3 | 0.42 | 0.43 | 34 | 0 |
| `5g_urllc` | 5G riêng (tham chiếu trần) | Lái tay (`teleop_only`) | 87/90 | 5.78 ± 2.61 | 0.7257 ± 0.0139 | 0.696 | 0.7778 | 56.1 | 0.95 | 0.00 | 0 | 0 |
| `5g_urllc` | 5G riêng (tham chiếu trần) | Hỗ trợ FSM (`shared_autonomy`) | 88/90 | 5.13 ± 0.20 | 0.7466 ± 0.0071 | 0.737 | 0.8030 | 56.0 | 0.95 | 0.42 | 0 | 0 |
| `ideal` | Lý tưởng (tham chiếu) | Lái tay (`teleop_only`) | 86/90 | 5.34 ± 0.80 | 0.7340 ± 0.0114 | 0.707 | 0.7863 | 0.0 | 1.00 | 0.00 | 0 | 0 |
| `ideal` | Lý tưởng (tham chiếu) | Hỗ trợ FSM (`shared_autonomy`) | 88/90 | 5.12 ± 0.39 | 0.7474 ± 0.0074 | 0.737 | 0.8039 | 0.0 | 1.00 | 0.43 | 0 | 0 |

### So sánh ghép cặp (`5g_embb_rural` vs `4g_lte`, 90 cặp = 3 tác vụ × 30 seed)
* **Lái tay (`teleop_only`):**
  * 5G công cộng nhanh hơn 4G ở **`85/87`** cặp cùng đạt (tiết kiệm trung bình **`4.34 s`**).
  * 4G áp sát dây (vỏ kim loại gần Pha hơn) so với 5G công cộng ở **`49/90`** cặp (chênh lệch khoảng hở vỏ trung bình **`1.3 mm`**).
* **Hỗ trợ FSM (`shared_autonomy`):**
  * 5G công cộng nhanh hơn 4G ở **`88/88`** cặp cùng đạt (tiết kiệm trung bình **`3.84 s`**).
  * 4G áp sát dây hơn 5G công cộng ở **`49/90`** cặp (chênh lệch trung bình **`2.3 mm`**).
* **Năng lượng hồ quang:** Với hệ số cân bằng `K = 2.6`, trên 5G công cộng trung bình `teleop_only` đạt `162.5 J` và `shared_autonomy` đạt `225.9 J`; trên 4G LTE là `318.4 J` và `354.5 J` (4G cao hơn chủ yếu do tốc độ bị giảm khi kéo mở FCO). Không đưa ra kết luận `shared_autonomy` tự giảm hồ quang so với lái tay.

---

## 5. Kết quả chi tiết 36 kịch bản chuẩn (`seed = 42`, kèm `autonomous_only` cục bộ)

* **Tỉ lệ đạt (ngưỡng vỏ ngoài `0.60 m`, không tự va chạm):** **`36/36`**.
* **Tổng bước vi phạm `< 0.60 m`:** **`0`** | **Đạt mốc `1.00 m` (Bảng 1.1):** **`0/36`**.
* **Khoảng cách vỏ→pha nhỏ nhất:** **`0.713 m`** (tương ứng tâm→pha **`0.765 m`**).

| Tác vụ | Mạng | Chế độ | Đạt | Thời gian (s) | Vỏ→Pha (m) | Tâm→Pha (m) | Hồ quang (J) | RTT (ms) | Tuổi video (ms) | $\beta$ FSM | Bước giữ WD | Vi phạm 0.60 m | Đạt 1.00 m |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clamp_install` | `ideal` | `teleop_only` | Đạt | 5.37 | 0.743 | 0.795 | 93.1 | 0.0 | 12 | 0.00 | 0 | 0 | Không |
| `clamp_install` | `ideal` | `shared_autonomy` | Đạt | 5.27 | 0.754 | 0.806 | 180.5 | 0.0 | 12 | 0.34 | 0 | 0 | Không |
| `clamp_install` | `ideal` | `autonomous_only` | Đạt | 5.67 | 0.755 | 0.807 | 93.1 | 0.0 | 12 | 1.00 | 0 | 0 | Không |
| `clamp_install` | `5g_urllc` | `teleop_only` | Đạt | 5.49 | 0.738 | 0.790 | 93.1 | 10.0 | 52 | 0.00 | 0 | 0 | Không |
| `clamp_install` | `5g_urllc` | `shared_autonomy` | Đạt | 5.27 | 0.751 | 0.803 | 196.0 | 10.0 | 52 | 0.34 | 0 | 0 | Không |
| `clamp_install` | `5g_urllc` | `autonomous_only` | Đạt | 5.67 | 0.755 | 0.807 | 93.1 | 10.0 | 52 | 1.00 | 0 | 0 | Không |
| `clamp_install` | `5g_embb_rural` | `teleop_only` | Đạt | 5.74 | 0.736 | 0.788 | 93.1 | 37.2 | 68 | 0.00 | 0 | 0 | Không |
| `clamp_install` | `5g_embb_rural` | `shared_autonomy` | Đạt | 5.45 | 0.750 | 0.802 | 203.8 | 38.0 | 69 | 0.33 | 0 | 0 | Không |
| `clamp_install` | `5g_embb_rural` | `autonomous_only` | Đạt | 5.67 | 0.755 | 0.807 | 93.1 | 37.9 | 69 | 1.00 | 0 | 0 | Không |
| `clamp_install` | `4g_lte` | `teleop_only` | Đạt | 8.79 | 0.727 | 0.779 | 93.1 | 137.6 | 141 | 0.00 | 0 | 0 | Không |
| `clamp_install` | `4g_lte` | `shared_autonomy` | Đạt | 8.00 | 0.746 | 0.798 | 196.0 | 136.7 | 141 | 0.32 | 0 | 0 | Không |
| `clamp_install` | `4g_lte` | `autonomous_only` | Đạt | 5.67 | 0.755 | 0.807 | 93.1 | 136.9 | 146 | 1.00 | 0 | 0 | Không |
| `fco_open` | `ideal` | `teleop_only` | Đạt | 5.20 | 0.742 | 0.794 | 298.0 | 0.0 | 12 | 0.00 | 0 | 0 | Không |
| `fco_open` | `ideal` | `shared_autonomy` | Đạt | 5.26 | 0.753 | 0.808 | 392.5 | 0.0 | 12 | 0.46 | 0 | 0 | Không |
| `fco_open` | `ideal` | `autonomous_only` | Đạt | 5.42 | 0.754 | 0.808 | 392.0 | 0.0 | 12 | 1.00 | 0 | 0 | Không |
| `fco_open` | `5g_urllc` | `teleop_only` | Đạt | 5.33 | 0.735 | 0.787 | 302.3 | 10.0 | 52 | 0.00 | 0 | 0 | Không |
| `fco_open` | `5g_urllc` | `shared_autonomy` | Đạt | 5.29 | 0.753 | 0.807 | 398.1 | 10.0 | 52 | 0.45 | 0 | 0 | Không |
| `fco_open` | `5g_urllc` | `autonomous_only` | Đạt | 5.42 | 0.754 | 0.808 | 392.0 | 10.0 | 52 | 1.00 | 0 | 0 | Không |
| `fco_open` | `5g_embb_rural` | `teleop_only` | Đạt | 5.86 | 0.729 | 0.781 | 324.4 | 38.0 | 69 | 0.00 | 0 | 0 | Không |
| `fco_open` | `5g_embb_rural` | `shared_autonomy` | Đạt | 5.60 | 0.753 | 0.805 | 417.6 | 37.9 | 70 | 0.45 | 0 | 0 | Không |
| `fco_open` | `5g_embb_rural` | `autonomous_only` | Đạt | 5.42 | 0.754 | 0.808 | 392.0 | 38.0 | 70 | 1.00 | 0 | 0 | Không |
| `fco_open` | `4g_lte` | `teleop_only` | Đạt | 11.32 | 0.727 | 0.779 | 680.9 | 141.3 | 151 | 0.00 | 0 | 0 | Không |
| `fco_open` | `4g_lte` | `shared_autonomy` | Đạt | 10.38 | 0.753 | 0.805 | 876.7 | 142.0 | 151 | 0.47 | 0 | 0 | Không |
| `fco_open` | `4g_lte` | `autonomous_only` | Đạt | 5.42 | 0.754 | 0.808 | 392.0 | 144.3 | 149 | 1.00 | 0 | 0 | Không |
| `fco_close` | `ideal` | `teleop_only` | Đạt | 4.90 | 0.733 | 0.785 | 35.6 | 0.0 | 12 | 0.00 | 0 | 0 | Không |
| `fco_close` | `ideal` | `shared_autonomy` | Đạt | 4.86 | 0.737 | 0.805 | 115.1 | 0.0 | 12 | 0.48 | 0 | 0 | Không |
| `fco_close` | `ideal` | `autonomous_only` | Đạt | 5.01 | 0.738 | 0.802 | 204.6 | 0.0 | 12 | 1.00 | 0 | 0 | Không |
| `fco_close` | `5g_urllc` | `teleop_only` | Đạt | 5.07 | 0.722 | 0.774 | 36.8 | 10.0 | 52 | 0.00 | 0 | 0 | Không |
| `fco_close` | `5g_urllc` | `shared_autonomy` | Đạt | 4.89 | 0.737 | 0.805 | 97.2 | 10.0 | 52 | 0.48 | 0 | 0 | Không |
| `fco_close` | `5g_urllc` | `autonomous_only` | Đạt | 5.01 | 0.738 | 0.802 | 204.6 | 10.0 | 52 | 1.00 | 0 | 0 | Không |
| `fco_close` | `5g_embb_rural` | `teleop_only` | Đạt | 5.76 | 0.713 | 0.765 | 35.7 | 38.1 | 70 | 0.00 | 0 | 0 | Không |
| `fco_close` | `5g_embb_rural` | `shared_autonomy` | Đạt | 5.29 | 0.737 | 0.805 | 88.7 | 38.1 | 69 | 0.47 | 0 | 0 | Không |
| `fco_close` | `5g_embb_rural` | `autonomous_only` | Đạt | 5.01 | 0.738 | 0.802 | 204.6 | 38.2 | 70 | 1.00 | 0 | 0 | Không |
| `fco_close` | `4g_lte` | `teleop_only` | Đạt | 11.19 | 0.724 | 0.776 | 90.6 | 140.4 | 147 | 0.00 | 0 | 0 | Không |
| `fco_close` | `4g_lte` | `shared_autonomy` | Đạt | 9.88 | 0.738 | 0.805 | 107.6 | 140.4 | 145 | 0.49 | 0 | 0 | Không |
| `fco_close` | `4g_lte` | `autonomous_only` | Đạt | 5.01 | 0.738 | 0.802 | 204.6 | 138.2 | 135 | 1.00 | 0 | 0 | Không |

---

## 6. Kiểm thử Stress Test an toàn điện & mất sóng

### 6.1. 6 kịch bản tất định (`seed = 42`)
| Kịch bản | Điều kiện | Đạt | E-STOP | Vỏ→Pha min (m) | Bước vi phạm 0.60 m | CBF can thiệp | Bước giữ WD | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `slip_cbf_off` | Trượt tay 4G LTE, **tắt CBF** | Không | Không | 0.335 | 147 | 0 | 0 | Tính là **thất bại** do vi phạm MAD vỏ ngoài |
| `slip_cbf_on` | Trượt tay 4G LTE, lái tay + **bật CBF** | Có | Không | 0.729 | 0 | 0 | 0 |  |
| `slip_5g_cbf_on` | Trượt tay mạnh 5G công cộng gần Pha C + **bật CBF** | Có | Không | 0.616 | 0 | 121 | 0 |  |
| `slip_shared` | Trượt tay 4G LTE, hỗ trợ FSM + **bật CBF** | Có | Không | 0.745 | 0 | 0 | 0 |  |
| `wet_boom_trip` | Cần gầu FRP ẩm (`60 MΩ` vs `500 MΩ`) | Không | boom_leakage_trip | 0.791 | 0 | 1 | 0 | Dòng rò max `205.1 µA` |
| `link_loss_hold` | Mất sóng hoàn toàn 2.0 s (`1.5–3.5 s`) trên 5G công cộng, `shared_autonomy` | Có | Không | 0.752 | 0 | 0 | 210 | Dịch chuyển đầu sào lúc mất sóng: `0.00 mm` |

### 6.2. 72 lượt trượt tay ngẫu nhiên (lái tay, bật CBF vỏ ngoài, 5G công cộng & 4G LTE)
* Số lượt vi phạm vỏ ngoài **`< 0.60 m` (QCVN 25 Bảng 1.3):** **`0/72`**.
* Số lượt xuống dưới `0.70 m` vỏ ngoài (tham chiếu): **`50/72`**.
* Khoảng cách vỏ→pha nhỏ nhất trong cả 72 lượt: **`0.615 m`** | Số lượt CBF kích hoạt: **`38/72`** | Số lượt tự va chạm: **`0/72`**.

---

## 7. Điện trường CSM 3D & dòng ngắn mạch lý thuyết

* Điện áp lưới: $V_{LL} = 22\text{ kV}$ ($V_\phi = 12.702\text{ kV}$ RMS). Sai số biên RMS của CSM 3D: **`152.3 V`** (`1.20%`).
* Ngưỡng vầng quang Peek (ACSR-120/19, $m_0 = 0.82$, $32^\circ\text{C}$): **`2253.4 kV/m` RMS**; đánh thủng hiệu chỉnh ($32^\circ\text{C}$, `75% RH`): **`1970.4 kV/m` RMS**.
* $E_{\text{rms}}$ nền tại đế UR10e: **`0.85 kV/m`**; cực đại tại cổ tay (đã nhân hệ số khuếch đại): **`3.9 kV/m`** (kẹp hotline) và **`2.9 kV/m`** (FCO).

| Dạng sự cố (cách trạm 500 MVA `4.5 km`, $R_f = 0.05\ \Omega$) | $I_{sc}$ (A RMS) | $V_\phi$ min tại cột (kV RMS) | Bảo vệ tác động |
| :--- | :---: | :---: | :--- |
| 1 pha C chạm đất (`SLG_C`) | **3,168 A** | 0.16 kV | Cắt nhanh `50` (`> 2000 A`, mở sau `80 ms`) |
| Ngắn mạch 2 pha (`LL_BC`) | **3,806 A** | 6.27 kV | Cắt nhanh `50` (`80 ms`) |
| Ngắn mạch 3 pha (`LLL`) | **4,379 A** | 0.22 kV | Cắt nhanh `50` (`80 ms`) |
