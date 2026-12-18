# HV22kV Robot Sim — Đồng mô phỏng 1:1 robot sửa chữa điện nóng 22 kV

Dự án đồng mô phỏng **tỉ lệ 1:1** (Python CPU cho tính toán vòng kín + **Isaac Sim 6.2 / Isaac Lab v3.0.0 GA** để phát lại quỹ đạo 3D và render video RTX Path Tracing) cho lưới phân phối **22 kV EVN**, đối chiếu theo **QCVN 25:2025/BCT** (Thông tư 41/2025/TT-BCT, hiệu lực 08/08/2025, thay thế QCVN 01:2020/BCT).

## Trạng thái thực tế của các thành phần

* **Đang chạy thật trong toàn bộ số liệu benchmark:**
  * **Tay máy UR10e + sào cách điện FRP 0.82 m** (IEC 60855-1) đặt trên gầu cách điện (`ROBOT_BASE_POS = (1.80, 1.92, 8.75) m`), kèm kiểm tra tự va chạm capsule 3D + gầu/trụ đỡ và chọn nhánh IK khuỷu hướng lên.
  * **3 thao tác:** `clamp_install` (lắp & siết kẹp hotline Pha C `25 N·m`), `fco_open` (`15° → 135°`), `fco_close` (`135° → 15°`).
  * **Điều khiển chia sẻ quyền dựa trên luật (`FSM` + `CBF`):** Bộ hỗ trợ cục bộ là máy trạng thái hữu hạn (FSM) khớp hệ số phản ứng `K = 2.6` và tốc độ siết `16 N·m/s` với mô hình người lái có thời gian phản xạ `200 ms` (**không** phải AI học sâu). Tốc độ bị giới hạn theo độ trễ mạng/video ($v_{\text{cap}} = 25\text{ mm} / L_{\text{loop}}$) và **dừng hẳn (`0 m/s`)** khi mất sóng/video.
  * **An toàn điện `QCVN 25:2025/BCT`:** Đo tới **vỏ kim loại ngoài** (capsule 3D) thay vì tâm khớp; ngưỡng kích hoạt CBF là **`0.60 m`** (Bảng 1.3 — làm việc có điện, *cần kỹ sư an toàn điện xác nhận*), đồng thời báo cáo song song với mốc **`1.00 m`** (Bảng 1.1 — không rào chắn). Mọi lượt vi phạm đều bị tính là **thất bại**.
  * **Điện trường & mạch điện:** CSM 3D (`data/field_map_22kv.npz`), mạch phasor/sequence 3 pha 22 kV + hồ quang năng lượng Ralph Lee + rơ-le 50/51 + dòng rò cần gầu FRP.
  * **Kênh mạng:** Gilbert-Elliott fading + HARQ + hàng đợi FIFO uplink dùng chung cho telemetry `256 B` và video `30 fps` (~`12 Mbps`, codec `25 ms`). So sánh chính là **5G công cộng (`5g_embb_rural`) vs 4G LTE (`4g_lte`)**; `5g_urllc` (5G riêng) và `ideal` chỉ là mốc tham chiếu trần.
* **Chỉ phát lại 3D (replay):** **NVIDIA Isaac Sim 6.2 / Isaac Lab v3.0.0 GA** phát lại quỹ đạo 6 khớp do Python tính qua PhysX PD + velocity feedforward và render 4 góc camera RTX Path Tracing (`1920×1200`).
* **Chưa dùng trong kết quả (khung mở rộng / tùy chọn):**
  * **PPO (`rsl-rl v5`):** Đạt 0% thành công sau 200 vòng thử nghiệm và **không được nạp** vào robot.
  * **NVIDIA Sionna:** Mặc định dùng đường cong xấp xỉ giải tích `analytical_ldpc_fallback` (chỉ chạy Sionna GPU nếu truyền `--with-sionna`).
  * **Gmsh + Elmer FEM:** Mới xuất file cấu hình trong `data/elmer/`, chưa chạy `ElmerSolver`.
  * **OpenModelica FMU:** Mới xuất `data/modelica/HV22kVFeeder.mo`, chưa biên dịch/ghép FMU.

Xem thêm:
* Đặc tả thông số 1:1: [docs/SPEC_22KV.md](docs/SPEC_22KV.md)
* Báo cáo phân tích kỹ thuật (tự sinh từ số liệu thật): [docs/ANALYSIS_REPORT.md](docs/ANALYSIS_REPORT.md)

## 1. Chạy trên máy local (CPU, 0 đồng)

```bash
cd /home/leedukjun/Desktop/hv22kv_robot_sim
python3 scripts/generate_assets.py      # Xuất USD (.usda) & texture procedural
python3 scripts/run_benchmark_local.py  # 36 lượt chuẩn + 6 stress test + 720 lượt (30 seed) + 72 lượt trượt ngẫu nhiên
python3 scripts/generate_report.py      # Sinh lại docs/ANALYSIS_REPORT.md
python3 -m unittest discover -s tests -v
```

## 2. Quay 4 video trên NVIDIA Brev (tự tạo → render → tải → tự xóa)

```bash
brev login
systemd-inhibit --what=sleep bash /home/leedukjun/Desktop/hv22kv_robot_sim/scripts/brev/run_all_and_delete.sh --mode demo
```

Nếu `massedcompute_L40S` gặp lỗi tạm, đổi sang `--gpu L40`. Kiểm tra lại `brev ls` sau khi chạy xong.
