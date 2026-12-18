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
- **3 dây pha (bố trí tam giác cân, $d_{AB} = d_{BC} = 1.17\text{ m}$):**
  - Pha A (vàng): $y = -1.10\text{ m}, z = 10.10\text{ m}$.
  - Pha B (xanh lục, sứ đỉnh): $y = 0.00\text{ m}, z = 10.50\text{ m}$.
  - Pha C (đỏ, pha thao tác): $y = +1.10\text{ m}, z = 10.10\text{ m}$.
- **Xà FCO:** Dài $2.20\text{ m}$, tại $x = 0.16\text{ m}, z = 8.95\text{ m}$.
- **3 cầu chì tự rơi FCO 24 kV:** Tại $y \in \{-0.85, 0.00, +0.85\}\text{ m}$, bản lề đáy $(0.48, y, 8.85)\text{ m}$, ống chì dài $0.38\text{ m}$, góc đóng $15^\circ$, góc mở $135^\circ$.

## 3. Robot UR10e & dụng cụ cách điện
- **Cánh tay:** Universal Robots **UR10e** (tầm với $1.30\text{ m}$, tải $12.5\text{ kg}$, mô-men khớp $[330, 330, 150, 56, 56, 56]\text{ N}\cdot\text{m}$).
- **Vị trí đế robot trên gầu cách điện:** $(1.60, 1.65, 9.00)\text{ m}$.
- **Sào thao tác cách điện FRP (IEC 60855-1):** Dài **$0.82\text{ m}$**, nặng $1.65\text{ kg}$ — đảm bảo cổ tay kim loại (`tool0`) luôn cách pha mang điện (gồm cả dây lánh FCO) $\ge 0.795\text{ m} > 0.70\text{ m}$ (**QCVN 01:2020/BCT**) ngay cả khi đầu công tác chạm trực tiếp vào pha C.
- **Tác vụ 1 — Lắp/tháo kẹp hotline:** Điểm kẹp $(1.30, 1.10, 10.10)\text{ m}$, mô-men siết chuẩn $25\text{ N}\cdot\text{m}$.
- **Tác vụ 2 — Đóng/ngắt FCO Pha C:** Vòng kéo đóng $(0.578, 0.850, 9.217)\text{ m} \leftrightarrow$ mở $(0.749, 0.850, 8.581)\text{ m}$.

## 4. Tiêu chuẩn an toàn điện & 5G
- **MAD (QCVN 01:2020/BCT, 22 kV):** $0.70\text{ m}$ cho mọi bộ phận kim loại trên cánh tay UR10e.
- **Dòng rò cần gầu FRP (ANSI A92.2 / IEEE 516):** Cảnh báo $50\ \mu\text{A}$, dừng khẩn cấp $100\ \mu\text{A}$.
- **Điện trường đánh thủng không khí:** $3000\text{ kV/m}$ (đỉnh, STP), hiệu chỉnh theo định luật Peek (nhiệt độ $32^\circ\text{C}$, áp suất $101\text{ kPa}$, độ ẩm $75\%$).
- **Mạng 5G NR / 4G LTE:** Hỗ trợ 4 cấu hình (`IDEAL`, `5G_URLLC`, `5G_EMBB_RURAL`, `4G_LTE`) với nhiễu EMI suy giảm SNR phụ thuộc trực tiếp vào điện trường $E_{\max}$ gần dây dẫn.
