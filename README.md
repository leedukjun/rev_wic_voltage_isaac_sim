# HV22kV Robot Sim — Đồng mô phỏng 1:1 robot sửa chữa điện nóng 22 kV

Hệ thống đồng mô phỏng **4 lớp tỉ lệ 1:1** cho lưới phân phối trung thế **22 kV EVN / QCVN 01:2020/BCT**:

1. **Cơ học & Robot 3D (Isaac Sim / Isaac Lab v3.0.0 GA):** Tay máy **UR10e** + **sào cách điện FRP 0.82 m** (IEC 60855-1, có vạch đỏ đánh dấu 0.70 m) đặt trên trụ nâng xe gầu cách điện, thực hiện đủ **3 thao tác**:
   * `clamp_install`: Lắp & siết kẹp rẽ nhánh hotline trên Pha C (`25 N·m`).
   * `fco_open`: Ngắt cầu chì tự rơi FCO 24 kV Pha C (`15° → 135°`).
   * `fco_close`: Đóng cầu chì tự rơi FCO 24 kV Pha C (`135° → 15°`).
2. **Điện trường cao thế 3D:** Phương pháp mô phỏng điện tích **CSM 3D** (3 dây ACSR-120/19 + ảnh gương mặt đất + cột/xà nối đất, sai số biên 1.2%) + bộ nội suy GPU PyTorch (`FieldMap3D`), kèm dự án **Gmsh + Elmer FEM** (`data/elmer/`).
3. **Mạch lưới 3 pha 22 kV:** Nguồn 110/22 kV (`500 MVA`), đường dây `4.5 km`, tải trục `~180 A/pha`, điện trở tiếp xúc kẹp, hồ quang đóng/cắt & chảy dây chì FCO, ngắn mạch 1LG/LL/LLL, rơ-le IEC `50/51`, dòng rò cần gầu FRP (`µA`), kèm mô hình **OpenModelica FMU** (`data/modelica/HV22kVFeeder.mo`).
4. **Mạng 5G NR / 4G LTE & Shared Autonomy:** Kênh hai chiều (Gilbert-Elliott fading, HARQ, nhiễu EMI suy giảm SNR theo $E_{\max}$, watchdog), cầu nối **NVIDIA Sionna**, bộ điều khiển **Shared Autonomy** thích nghi $\beta \in [0.15, 0.92]$ và **hàng rao an toàn điện CBF**.

Xem tài liệu chi tiết:
* Đặc tả thông số 1:1: [docs/SPEC_22KV.md](docs/SPEC_22KV.md)
* Báo cáo phân tích kỹ thuật (tự sinh từ số liệu thật): [docs/ANALYSIS_REPORT.md](docs/ANALYSIS_REPORT.md)

---

## 1. Chạy trên máy local (CPU, 0 đồng)

```bash
cd /home/leedukjun/Desktop/hv22kv_robot_sim
python3 scripts/generate_assets.py      # Generate 6 1:1 USD files (assets/usd/*.usda)
python3 scripts/export_modelica.py      # Export OpenModelica model (.mo / .mos)
python3 scripts/run_sionna_5g.py        # Generate 5G SNR->BLER lookup table
python3 scripts/build_field_map.py      # Solve 3D CSM E-field + export Elmer FEM + plot contours
python3 scripts/run_benchmark_local.py  # Run 36 main scenarios + 4 stress tests + export CSV/JSON/PNG
python3 scripts/generate_report.py      # Regenerate docs/ANALYSIS_REPORT.md
python3 -m unittest discover -s tests -v
```

## 2. Chạy toàn bộ vòng kín 1 lệnh trên NVIDIA Brev (không cần nhập thêm gì)

Chỉ cần đăng nhập `brev login` **1 lần duy nhất** trước (do xác thực OAuth qua trình duyệt), sau đó chạy:

```bash
brev login
cd /home/leedukjun/Desktop/hv22kv_robot_sim

# Single-command closed-loop run: create L40S -> install Isaac Sim/Lab + Elmer FEM -> record 4 HUD MP4 videos
# -> train PPO (200 iters) -> pull outputs & logs -> DELETE instance immediately -> update benchmark & report!
bash scripts/brev/run_all_and_delete.sh
```

Tùy chọn thêm (nếu muốn):
* Chỉ quay 4 video, bỏ qua train PPO cho nhanh: `bash scripts/brev/run_all_and_delete.sh --mode demo`
* Dùng GPU rẻ hơn (vẫn có RT Core): `bash scripts/brev/run_all_and_delete.sh --gpu L4`
* Bật thêm hiệu chỉnh **NVIDIA Sionna** (cài ở venv riêng, tải thêm ~5 GB): `bash scripts/brev/run_all_and_delete.sh --with-sionna`
* Giới hạn thời gian tối đa (mặc định 90 phút, quá giờ tự ngắt & xóa máy): `--timeout-min 60`
* Kiểm tra GPU/giá trước (**không tạo máy, không tốn tiền**): `bash scripts/brev/run_on_brev.sh --dry-run`
* Nếu muốn chạy thử từng bước và giữ máy để debug: dùng trực tiếp `scripts/brev/run_on_brev.sh --mode smoke` rồi `--reuse --mode demo --delete-on-success`.
