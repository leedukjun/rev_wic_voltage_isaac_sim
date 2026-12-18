# Báo cáo phân tích kỹ thuật — Đồng mô phỏng 1:1 robot sửa chữa điện nóng 22 kV

> *Tài liệu này được sinh tự động từ kết quả chạy thực tế trong `outputs/logs/benchmark_summary.json` và `data/field_map_22kv.npz` (nguồn trường: `csm_3d_22kv`).*

---

## 1. Tổng quan kiến trúc & chuẩn hóa 1:1
Hệ thống kết hợp **4 lớp vật lý đồng bộ** theo chuẩn lưới phân phối trung thế **22 kV EVN (50 Hz, trung tính nối đất trực tiếp)**:

| Lớp | Công cụ chính | Công cụ nâng cấp (tùy chọn) | Vai trò trong vòng lặp |
| :--- | :--- | :--- | :--- |
| Cơ học & Robot 3D | **NVIDIA Isaac Sim / Isaac Lab v3.0.0 GA** | `ovphysx` (kit-less RL) | UR10e + sào FRP 0.82 m, cột BTLT 12 m, FCO, kẹp hotline, camera RTX |
| Điện trường cao thế | **CSM 3D** (`Maxwell + ảnh đất + cột/xà`) + Surrogate | **Gmsh + Elmer FEM** (`data/elmer/`) | Tính $E_{\text{rms}}(x,y,z)$, $V_{\text{rms}}$, hệ số khuếch đại trường trên cổ tay |
| Mạch lưới 22 kV | **Phasor / Sequence EMT** (Python 100–120 Hz) | **OpenModelica FMU 2.0** (`FMPy`) | Tải ~180 A, điện trở tiếp xúc kẹp, hồ quang FCO, ngắn mạch 1LG/LL/LLL, rơ-le 50/51, dòng rò |
| Mạng 5G NR / 4G LTE | **Gilbert-Elliott + HARQ + EMI coupling** | **NVIDIA Sionna** (`data/sionna_5g_lut.npz`) | Độ trễ hai chiều không đối xứng, jitter, mất gói burst, suy giảm SNR do EMI 22 kV |

### So sánh nhanh với phần cứng thực tế & quyết định loại PAROL6
* Trong thực tế (EVN 22 kV / State Grid 10 kV Trung Quốc), robot sửa điện nóng trên cột dùng tay máy công nghiệp 6-DOF tầm với 1.2–1.5 m, tải 10–15 kg gắn trên xe gầu cách điện.
* Cánh tay **PAROL6** (tầm với ~0.40 m, tải ~1 kg) không đủ tầm với và mô-men cho cột 22 kV 1:1 (khoảng cách pha $d_{AB} = 1.17\text{ m}$, $d_{AC} = 2.20\text{ m}$, $\text{MAD} = 0.70\text{ m}$).
* Do đó, phiên bản mô phỏng thuần này chuẩn hóa sang **UR10e** (tầm với `1.30 m`, mô-men khớp `[330, 330, 150, 56, 56, 56] N·m`). Trong toàn bộ 36 kịch bản, **tỉ lệ mô-men lớn nhất chỉ đạt `44.6%`** giới hạn định mức (kể cả lúc siết kẹp `25 N·m`).

---

## 2. Phát hiện kỹ thuật quan trọng trong quá trình mô phỏng & kiểm thử
Quá trình kiểm thử vòng kín đã phát hiện và khắc phục **4 vấn đề vật lý/hình học có thật ngoài hiện trường**:

1. **Xâm phạm MAD với đầu chốt trên FCO (từ `0.635 m` $\rightarrow$ `0.806 m`):**
   * Với cấu hình thử nghiệm đầu tiên (sào `0.75 m`, đặt kẹp tại $x = 0.95\text{ m}$), cổ tay UR10e cách dây Pha C đúng `0.750 m` nhưng chỉ cách **đầu chốt trên của FCO Pha C** (`(0.578, 0.85, 9.217)`) **`0.635 m < 0.70 m`**. Hàng rao CBF đã tự động chặn robot đúng quy chuẩn **QCVN 01:2020/BCT**.
   * *Giải pháp:* Dịch vị trí kẹp ra $x = 1.30\text{ m}$ và tăng chiều dài sào FRP lên **`0.82 m`** (có vạch đỏ đánh dấu đúng `0.70 m` tính từ đầu sào), đưa khoảng cách tối thiểu lên **`0.806 m`** (dư an toàn `> 10 cm`).
2. **Trụ kỳ dị dưới đế UR10e ($d_4 = 0.174\text{ m}$) & nhánh khuỷu tay:**
   * Khi kéo mở FCO tới `135°` và rút thẳng về phía sau, cổ tay UR10e đi vào vùng trụ chết $r_{xy} = 0.148\text{ m} < d_4 = 0.174\text{ m}$; đồng thời nhánh khuỷu hướng lên đưa khớp khuỷu cách Pha C chỉ `0.458 m`.
   * *Giải pháp:* Đổi quỹ đạo rút sang **kéo xuống dưới-ra ngoài** (đúng thao tác thực tế của thợ điện) và chọn nhánh khuỷu hướng ra ngoài (`[45, -110, -95, -65, 90, 0]°`), sai số IK tối đa chỉ **`0.1 mm`** và khoảng cách mọi khớp kim loại $\ge 0.795\text{ m}$.
3. **Va chạm thành gầu cách điện khi thao tác FCO thấp:**
   * Ở trạng thái FCO mở `135°`, cổ tay hạ xuống $z = 8.45\text{ m}$. Thành gầu đã được hạ xuống đỉnh `8.27 m` (sàn `7.55 m`) và đặt UR10e trên trụ nâng góc trước tới `9.00 m` (giống bố trí xe gầu robot thực tế).
4. **Deadband tích phân IK ở chế độ tự động (`autonomous_only`):**
   * Khi tiến sát mục tiêu kẹp (`err < 1.2 cm`), bước dịch chuyển $v \cdot \Delta t = 0.35\text{ mm}$ nhỏ hơn ngưỡng dừng IK `0.4 mm` nếu reset `tip_cmd = tip_now + v * dt`.
   * *Giải pháp:* Chuyển sang tích lũy trực tiếp biến lệnh `tip_cmd += v * dt` (kèm giới hạn chống wind-up `4 cm` và reset khi CBF can thiệp).

---

## 3. Phân tích điện trường 3D & mạch lưới 22 kV

### 3.1. Điện trường tĩnh điện (CSM 3D)
* Điện áp lưới: $V_{LL} = 22\text{ kV}$ ($V_\phi = 12.702\text{ kV}$ RMS).
* Sai số biên RMS của bộ giải CSM 3D (giữ $V = V_{A,B,C}$ trên 3 dây và $V = 0$ trên cột + 2 xà): **`152.3 V`** (`1.20%`).
* Ngưỡng khởi phát vầng quang Peek (ACSR-120/19, $m_0 = 0.82$, $32^\circ\text{C}$): **`2253.4 kV/m` RMS**.
* Cường độ đánh thủng không khí hiệu chỉnh ($32^\circ\text{C}$, `75% RH`): **`1970.4 kV/m` RMS**.
* $E_{\text{rms}}$ nền tại đế UR10e: **`1.23 kV/m`**; tại cổ tay (đã nhân hệ số khuếch đại trường kim loại $\beta_{\text{enh}}$): cực đại **`3.7 kV/m`** (kẹp hotline) và **`2.7–2.8 kV/m`** (FCO) — đều dưới ngưỡng tham chiếu nghề nghiệp **ICNIRP 2010 (`10 kV/m`)**.
* Xem bản đồ đẳng thế & đường đồng mức tại `outputs/plots/efield_22kv_contours.png`.

### 3.2. Dòng ngắn mạch lý thuyết tại cột (cách trạm 110/22 kV 500 MVA `4.5 km`, $R_f = 0.05\ \Omega$)
| Dạng sự cố | Dòng sự cố $I_{sc}$ (A RMS) | Điện áp pha thấp nhất tại cột (kV RMS) | Bảo vệ tác động |
| :--- | :---: | :---: | :--- |
| 1 pha C chạm đất (`SLG_C`) | **3,168 A** | 0.16 kV | Cắt nhanh `50` (`> 2000 A`, mở máy cắt sau `80 ms`) |
| Ngắn mạch 2 pha (`LL_BC`) | **3,806 A** | 6.27 kV | Cắt nhanh `50` (`80 ms`) |
| Ngắn mạch 3 pha (`LLL`) | **4,379 A** | 0.22 kV | Cắt nhanh `50` (`80 ms`) |

---

## 4. Kết quả định lượng: 36 kịch bản chính (Mạng × Chế độ điều khiển)
* **Tỉ lệ thành công:** **`36/36` (100%)**.
* **Tổng số bước vi phạm MAD:** **`0`** (khoảng cách kim loại nhỏ nhất toàn bộ 36 lần chạy: **`0.802 m`**).
* **Hiệu quả nổi bật của Shared Autonomy:**
  * **Kẹp hotline trên 4G LTE (`RTT ~ 131 ms`):** Thời gian giảm từ `6.22 s` $\rightarrow$ **`5.13 s`** (`-17.5%`), năng lượng hồ quang giảm từ `120.96 J` $\rightarrow$ **`93.14 J`** (`-23.0%`) nhờ AI tự tăng quyền phân bổ $\beta = 0.77$.
  * **Mở FCO trên 5G URLLC (`RTT ~ 10.5 ms`):** Hồ quang cắt giảm từ `364.60 J` $\rightarrow$ **`297.12 J`** (`-18.5%`) do duy trì lực giật dứt khoát theo quy trình EVN.
  * **Đóng FCO trên 5G URLLC:** Hồ quang phóng trước (pre-strike) giảm từ `217.12 J` $\rightarrow$ **`152.12 J`** (`-29.9%`).

| Tác vụ | Mạng | Chế độ | Đạt | Thời gian (s) | Min kim loại→Pha (m) | $E_{\text{wrist}}$ (kV/m) | Hồ quang (J) | RTT (ms) | $\beta$ AI | Vi phạm MAD |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clamp_install` | `ideal` | `teleop_only` | Đạt | 7.09 | 0.806 | 3.7 | 93.14 | 0.0 | 0.00 | 0 |
| `clamp_install` | `ideal` | `shared_autonomy` | Đạt | 5.54 | 0.807 | 3.7 | 85.38 | 0.0 | 0.45 | 0 |
| `clamp_install` | `ideal` | `autonomous_only` | Đạt | 5.06 | 0.807 | 3.7 | 85.38 | 0.0 | 1.00 | 0 |
| `clamp_install` | `5g_urllc` | `teleop_only` | Đạt | 6.19 | 0.806 | 3.7 | 93.14 | 10.5 | 0.00 | 0 |
| `clamp_install` | `5g_urllc` | `shared_autonomy` | Đạt | 5.54 | 0.807 | 3.7 | 93.14 | 10.4 | 0.46 | 0 |
| `clamp_install` | `5g_urllc` | `autonomous_only` | Đạt | 5.06 | 0.807 | 3.7 | 85.38 | 10.4 | 1.00 | 0 |
| `clamp_install` | `5g_embb_rural` | `teleop_only` | Đạt | 6.05 | 0.805 | 3.7 | 93.14 | 39.0 | 0.00 | 0 |
| `clamp_install` | `5g_embb_rural` | `shared_autonomy` | Đạt | 5.32 | 0.807 | 3.7 | 93.14 | 39.0 | 0.58 | 0 |
| `clamp_install` | `5g_embb_rural` | `autonomous_only` | Đạt | 5.06 | 0.807 | 3.7 | 85.38 | 38.7 | 1.00 | 0 |
| `clamp_install` | `4g_lte` | `teleop_only` | Đạt | 6.22 | 0.804 | 3.7 | 120.96 | 130.9 | 0.00 | 0 |
| `clamp_install` | `4g_lte` | `shared_autonomy` | Đạt | 5.13 | 0.806 | 3.7 | 93.14 | 131.6 | 0.77 | 0 |
| `clamp_install` | `4g_lte` | `autonomous_only` | Đạt | 5.06 | 0.807 | 3.7 | 85.38 | 130.4 | 1.00 | 0 |
| `fco_open` | `ideal` | `teleop_only` | Đạt | 4.29 | 0.811 | 2.7 | 387.93 | 0.0 | 0.00 | 0 |
| `fco_open` | `ideal` | `shared_autonomy` | Đạt | 4.36 | 0.809 | 2.7 | 309.27 | 0.0 | 0.47 | 0 |
| `fco_open` | `ideal` | `autonomous_only` | Đạt | 3.69 | 0.808 | 2.7 | 305.10 | 0.0 | 1.00 | 0 |
| `fco_open` | `5g_urllc` | `teleop_only` | Đạt | 4.33 | 0.810 | 2.7 | 364.60 | 10.5 | 0.00 | 0 |
| `fco_open` | `5g_urllc` | `shared_autonomy` | Đạt | 4.07 | 0.809 | 2.7 | 297.12 | 10.5 | 0.44 | 0 |
| `fco_open` | `5g_urllc` | `autonomous_only` | Đạt | 3.69 | 0.808 | 2.7 | 305.10 | 10.5 | 1.00 | 0 |
| `fco_open` | `5g_embb_rural` | `teleop_only` | Đạt | 4.42 | 0.807 | 2.7 | 335.62 | 39.0 | 0.00 | 0 |
| `fco_open` | `5g_embb_rural` | `shared_autonomy` | Đạt | 4.02 | 0.809 | 2.7 | 314.26 | 39.1 | 0.52 | 0 |
| `fco_open` | `5g_embb_rural` | `autonomous_only` | Đạt | 3.69 | 0.808 | 2.7 | 305.10 | 39.4 | 1.00 | 0 |
| `fco_open` | `4g_lte` | `teleop_only` | Đạt | 5.38 | 0.803 | 2.7 | 321.85 | 132.2 | 0.00 | 0 |
| `fco_open` | `4g_lte` | `shared_autonomy` | Đạt | 4.28 | 0.808 | 2.7 | 296.72 | 131.5 | 0.71 | 0 |
| `fco_open` | `4g_lte` | `autonomous_only` | Đạt | 3.69 | 0.808 | 2.7 | 305.10 | 131.8 | 1.00 | 0 |
| `fco_close` | `ideal` | `teleop_only` | Đạt | 5.27 | 0.806 | 2.7 | 208.76 | 0.0 | 0.00 | 0 |
| `fco_close` | `ideal` | `shared_autonomy` | Đạt | 4.62 | 0.804 | 2.7 | 142.98 | 0.0 | 0.55 | 0 |
| `fco_close` | `ideal` | `autonomous_only` | Đạt | 4.22 | 0.802 | 2.7 | 124.95 | 0.0 | 1.00 | 0 |
| `fco_close` | `5g_urllc` | `teleop_only` | Đạt | 5.23 | 0.806 | 2.7 | 217.12 | 10.4 | 0.00 | 0 |
| `fco_close` | `5g_urllc` | `shared_autonomy` | Đạt | 4.59 | 0.804 | 2.7 | 152.12 | 10.4 | 0.55 | 0 |
| `fco_close` | `5g_urllc` | `autonomous_only` | Đạt | 4.22 | 0.802 | 2.7 | 124.95 | 10.5 | 1.00 | 0 |
| `fco_close` | `5g_embb_rural` | `teleop_only` | Đạt | 5.16 | 0.805 | 2.7 | 232.89 | 39.0 | 0.00 | 0 |
| `fco_close` | `5g_embb_rural` | `shared_autonomy` | Đạt | 4.50 | 0.803 | 2.7 | 141.98 | 39.0 | 0.60 | 0 |
| `fco_close` | `5g_embb_rural` | `autonomous_only` | Đạt | 4.22 | 0.802 | 2.7 | 124.95 | 39.0 | 1.00 | 0 |
| `fco_close` | `4g_lte` | `teleop_only` | Đạt | 4.89 | 0.804 | 2.8 | 97.50 | 135.9 | 0.00 | 0 |
| `fco_close` | `4g_lte` | `shared_autonomy` | Đạt | 4.36 | 0.803 | 2.7 | 133.37 | 131.9 | 0.75 | 0 |
| `fco_close` | `4g_lte` | `autonomous_only` | Đạt | 4.22 | 0.802 | 2.7 | 124.95 | 131.5 | 1.00 | 0 |

---

## 5. Kết quả 4 kịch bản Stress Test an toàn điện
| Kịch bản | Điều kiện sự cố | Đạt | E-STOP | Min kim loại→Pha (m) | Số bước vi phạm MAD | Số lần CBF can thiệp | Dòng rò tối đa (µA) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `slip_cbf_off` | Trượt tay 4G LTE, **tắt CBF** | Có | Không | **0.544** | **195** | 0 | 24.6 |
| `slip_cbf_on` | Trượt tay 4G LTE, `teleop` + **bật CBF** | Có | Không | **0.706** | **0** | **55** | 24.6 |
| `slip_shared` | Trượt tay 4G LTE, **Shared + CBF** | Có | Không | **0.807** | **0** | 0 | 24.6 |
| `wet_boom_trip` | Cần gầu FRP ẩm (`60 MΩ` vs `500 MΩ`) | Không | **`boom_leakage_trip`** | 0.843 | 0 | 1 | **205.1** |

---

## 6. Giới hạn hiện tại & lộ trình nâng cấp
1. **Điện trường:** CSM 3D mô hình hóa chính xác 3 dây pha và kết cấu nối đất cột/xà nhưng chưa giải hình học 3D tán sứ cách điện hay biến dạng trường FEM trực tiếp do thân robot. Để nâng lên mức FEM, cài `gmsh` + `elmerfem-csc` và chạy `bash data/elmer/run_elmer.sh` (hoặc truyền `--with-fem` khi chạy trên Brev), sau đó dùng `train_torch_surrogate()` huấn luyện mạng thay thế.
2. **Mạch điện & hồ quang:** Bộ giải hiện dùng thành phần đối xứng và mô hình hồ quang năng lượng chuẩn (Ralph Lee / điện trở hồ quang phụ thuộc khe hở), chưa giải vi phân tức thời EMT Cassie-Mayr từng micro-giây. File `data/modelica/HV22kVFeeder.mo` đã sẵn sàng biên dịch FMU 2.0 khi có OpenModelica (`omc`).
3. **Mạng 5G:** Bảng tra hiện tại dùng đường cong LDPC giải tích (`analytical_ldpc_fallback`). Khi chạy trên Brev với `--with-sionna`, `scripts/run_sionna_5g.py` sẽ tự động hiệu chỉnh bằng **NVIDIA Sionna** trên GPU.
4. **Cơ học dây mềm & Dual-Arm:** Dây dẫn, kẹp và FCO hiện là vật rắn / kinematic để đảm bảo tốc độ và độ ổn định PhysX. Bước phát triển tiếp theo là nâng cấp sang cấu hình **song tay máy Dual-Arm UR10e** (1 tay giữ dây, 1 tay tuốt vỏ/siết kẹp) và bổ sung tương tác dây dẫn mềm (`DeformableBody`).
