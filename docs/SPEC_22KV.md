# Đặc tả kỹ thuật 1:1 — Robot sửa chữa điện nóng 22 kV (EVN)

## 1. Hệ thống lưới điện 22 kV
- **Cấp điện áp danh định:** $V_{LL} = 22\text{ kV}$ RMS (50 Hz, 3 pha trung tính nối đất trực tiếp).
- **Điện áp pha:** $V_\phi = 12.702\text{ kV}$ RMS ($V_{\phi,\text{peak}} = 17.963\text{ kV}$).
- **Điện áp làm việc lớn nhất / BIL:** $U_m = 24\text{ kV}$ / $\text{BIL} = 125\text{ kV}$.
- **Trạm nguồn 110/22 kV:** $S_{sc} = 500\text{ MVA}$, $X/R = 7.0$ ($Z_{1s} = 0.137 + j0.958\ \Omega$).
- **Đường dây trục (4.5 km tới cột):** **ACSR-120/19** ($d = 15.2\text{ mm}$, $R_1 = 0.244\ \Omega/\text{km}$, $X_1 = 0.365\ \Omega/\text{km}$, $I_{\max} = 390\text{ A}$).
- **Tải trục:** $6.86\text{ MVA}$, $\cos\varphi = 0.90$ ($\approx 180\text{ A}/\text{pha}$).
- **Nhánh rẽ kẹp hotline (Pha C):** $250\text{ kVA}$, $\cos\varphi = 0.90$ ($\approx 19.7\text{ A}$).
- **Nhánh FCO (Pha C):** $160\text{ kVA}$, $\cos\varphi = 0.92$ ($\approx 12.6\text{ A}$).

## 2. Hình học cột điện BTLT 12 m (tỉ lệ 1:1)
- **Hệ tọa độ:** Gốc $(0,0,0)$ tại chân cột; $+X$ dọc đường dây hướng về xe gầu; $+Y$ dọc xà ngang; $+Z$ hướng lên.
- **Thân cột:** Cao nổi $10.20\text{ m}$ (chôn sâu $1.80\text{ m}$), bán kính đáy $0.175\text{ m}$, đỉnh $0.095\text{ m}$.
- **Xà đỡ sứ chính:** Thép góc `L75x75x8`, dài $2.40\text{ m}$, tại $x = 0.14\text{ m}, z = 9.80\text{ m}$.
- **3 dây pha (tam giác cân, $d_{AB} = d_{BC} = 1.17\text{ m}$):** Pha A $(-1.10, 10.10)$, Pha B $(0.00, 10.50)$, Pha C $(+1.10, 10.10)\text{ m}$.
- **Xà FCO:** Dài $2.20\text{ m}$, tại $x = 0.16\text{ m}, z = 8.95\text{ m}$.
- **3 cầu chì tự rơi FCO 24 kV:** Tại $y \in \{-0.85, 0.00, +0.85\}\text{ m}$, bản lề đáy $(0.48, y, 8.85)\text{ m}$, ống chì dài $0.38\text{ m}$, góc đóng $15^\circ$, góc mở $135^\circ$.

## 3. Robot UR10e & dụng cụ cách điện
- **Cánh tay:** Universal Robots **UR10e** (tầm với $1.30\text{ m}$, tải $12.5\text{ kg}$, mô-men khớp $[330, 330, 150, 56, 56, 56]\text{ N}\cdot\text{m}$).
- **Vị trí đế robot & gầu cách điện:** Đế `(1.80, 1.92, 8.75) m`, tâm gầu `(1.94, 2.04) m`, sàn gầu `7.35 m`, kích thước `(1.05, 0.90, 0.72) m` (đỉnh vành `8.07 m`).
- **Sào thao tác cách điện FRP (IEC 60855-1):** Dài **`0.82 m`**, nặng `1.65 kg`. Khi đo tới **vỏ kim loại ngoài** của UR10e, khoảng cách tối thiểu tới Pha C và chốt FCO đạt `~0.73–0.76 m` (đạt ngưỡng `0.60 m` Bảng 1.3; chưa đạt `1.00 m` Bảng 1.1).
- **Tác vụ 1 — Lắp/siết kẹp hotline:** Điểm kẹp `(1.30, 1.10, 10.10) m`, mô-men siết chuẩn `25 N·m`.
- **Tác vụ 2 — Đóng/ngắt FCO Pha C:** Vòng kéo đóng `(0.578, 0.850, 9.217) m` $\leftrightarrow$ mở `(0.749, 0.850, 8.581) m`.

## 4. Tiêu chuẩn an toàn điện & kênh mạng
- **Quy chuẩn:** **QCVN 25:2025/BCT** (Thông tư 41/2025/TT-BCT, hiệu lực 08/08/2025, thay thế QCVN 01:2020/BCT), cấp 22 kV (nhóm `>15–35 kV`):
  - **Bảng 1.1 (không rào chắn tạm thời):** `1.00 m`.
  - **Bảng 1.2 (có rào chắn tạm thời):** `0.60 m`.
  - **Bảng 1.3 (làm việc có điện `>1–35 kV`, khoảng cách tới phần có điện xung quanh chưa bọc cách điện):** **`0.60 m`** *(ngưỡng chính trong code; cần kỹ sư an toàn điện xác nhận)*.
  - *Lưu ý:* Đo tới **vỏ kim loại ngoài** của từng khâu (capsule 3D), không đo tâm khớp. Mọi lượt vi phạm `< 0.60 m` được tính là thất bại.
- **Dòng rò cần gầu FRP (ANSI A92.2 / IEEE 516):** Cảnh báo `50 µA`, dừng khẩn cấp `100 µA`.
- **Điện trường đánh thủng không khí:** `3000 kV/m` (đỉnh, STP), hiệu chỉnh theo định luật Peek (`32 °C`, `101 kPa`, `75% RH`).
- **Mạng 5G NR / 4G LTE:** Cấu hình so sánh chính là **`5g_embb_rural` (5G công cộng)** vs **`4g_lte`**; `5g_urllc` (5G riêng) và `ideal` là mốc tham chiếu trần. Kênh mô phỏng Gilbert-Elliott fading + HARQ + hàng đợi FIFO uplink dùng chung cho telemetry `256 B` và video `30 fps` (~`12 Mbps`, codec `25 ms`), tốc độ giảm theo $v_{\text{cap}} = 25\text{ mm} / L_{\text{loop}}$, và dừng hẳn `0 m/s` khi mất sóng/video.
