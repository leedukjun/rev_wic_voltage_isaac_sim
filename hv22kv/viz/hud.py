"""Render 22 kV + 5G + Shared Autonomy + CBF telemetry HUD onto MP4 video frames.

Appends a 100 px info strip below the dual-camera frame (1920x540 -> 1920x640,
divisible by 16 to avoid H.264/MP4 encoding warnings). Uses Pillow (bundled with matplotlib).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from hv22kv.constants import CLAMP_TORQUE_NOMINAL_NM, MAD_QCVN_22KV_M


@dataclass
class HUDFrameData:
    time_s: float
    task: str
    stage: str
    mode: str
    network: str
    min_metal_phase_m: float
    min_metal_ground_m: float
    e_wrist_kv_m: float
    v_phase_c_kv: float
    i_phase_c_a: float
    i_branch_a: float
    i_leak_ua: float
    arc_energy_j: float
    arcing: bool
    rtt_ms: float
    snr_db: float
    beta: float
    cbf_active: bool
    estop: bool
    clamp_nm: float
    fco_deg: float
    slip_active: bool = False
    watchdog_hold: bool = False
    video_age_ms: float = 0.0
    renderer_label: str = "RTX"


_FONT_CACHE = {}


def _load_font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ):
        if os.path.isfile(path):
            font = ImageFont.truetype(path, size=size)
            _FONT_CACHE[size] = font
            return font
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _draw_bar(draw, xy: Tuple[int, int, int, int], frac: float, fill_rgb: Tuple[int, int, int], marker_frac: float | None = None) -> None:
    x0, y0, x1, y1 = xy
    draw.rectangle([x0, y0, x1, y1], fill=(34, 39, 48), outline=(92, 102, 118), width=1)
    f = max(0.0, min(1.0, float(frac)))
    if f > 0.0:
        draw.rectangle([x0 + 1, y0 + 1, int(x0 + 1 + (x1 - x0 - 2) * f), y1 - 1], fill=fill_rgb)
    if marker_frac is not None:
        mx = int(x0 + (x1 - x0) * max(0.0, min(1.0, marker_frac)))
        draw.line([(mx, y0 - 2), (mx, y1 + 2)], fill=(255, 90, 90), width=2)


def _draw_pill(draw, x: int, y: int, text: str, font, sx: float, min_w: float = 200.0) -> None:
    pw = max(int(round(min_w * sx)), int(round((len(text) * 10.2 + 28) * sx)))
    ph = int(round(28 * sx))
    draw.rectangle([x, y, x + pw, y + ph], fill=(15, 18, 24))
    draw.text((x + int(round(10 * sx)), y + int(round(4 * sx))), text, fill=(230, 240, 255), font=font)


def _draw_badges_and_strip(draw, w: int, h: int, bar_height: int, data: HUDFrameData) -> None:
    sx = w / 1920.0
    sy = bar_height / 100.0
    f_sm = _load_font(max(12, int(round(15 * sx))))
    f_md = _load_font(max(14, int(round(18 * sx))))
    f_lg = _load_font(max(16, int(round(20 * sx))))

    def _px(v: float) -> int:
        return int(round(v * sx))

    def _py(v: float) -> int:
        return h + int(round(v * sy))

    badges = []
    if data.estop:
        badges.append(("E-STOP TRIPPED", (215, 35, 35)))
    elif data.min_metal_phase_m < MAD_QCVN_22KV_M:
        badges.append(("MAD VIOLATION!", (215, 35, 35)))
    elif data.watchdog_hold:
        badges.append(("LINK LOSS - HOLD", (195, 55, 115)))
    elif data.cbf_active:
        badges.append(("CBF SHIELD ACTIVE", (230, 140, 15)))
    else:
        badges.append(("SAFE | QCVN25 T1.3", (22, 155, 90)))
    if data.arcing:
        badges.append(("ARC FLASH!", (245, 95, 25)))
    if data.slip_active:
        badges.append(("SLIP INJECTED", (175, 45, 200)))

    bx = w - _px(14)
    for text, color in reversed(badges):
        tw = max(_px(130), int(round((len(text) * 10.2 + 26) * sx)))
        draw.rectangle([bx - tw, _px(10), bx, _px(40)], fill=color, outline=(255, 255, 255), width=1)
        draw.text((bx - tw + _px(12), _px(15)), text, fill=(255, 255, 255), font=f_sm)
        bx -= tw + _px(10)

    draw.line([(0, h), (w, h)], fill=(0, 185, 210), width=max(2, _px(2)))
    col_w = w // 4
    pad_x = _px(18)

    x = pad_x
    draw.text((x, _py(12)), f"{data.task.upper()}  [{data.stage.upper()}]", fill=(255, 225, 110), font=f_lg)
    draw.text((x, _py(42)), f"Mode: {data.mode}   t = {data.time_s:5.2f} s", fill=(205, 215, 228), font=f_sm)
    draw.text((x, _py(68)), "Robot: UR10e + 0.82m FRP Stick (1:1)", fill=(150, 165, 185), font=f_sm)

    x = col_w + pad_x
    draw.text((x, _py(12)), "22 kV GRID & E-FIELD", fill=(90, 215, 245), font=f_md)
    draw.text((x, _py(40)), f"Vc:{data.v_phase_c_kv:5.2f}kV  Ic:{data.i_phase_c_a:5.1f}A  Ib:{data.i_branch_a:4.1f}A", fill=(225, 232, 240), font=f_sm)
    arc_col = (255, 130, 60) if data.arcing else (200, 210, 222)
    draw.text((x, _py(66)), f"Ew:{data.e_wrist_kv_m:4.1f}kV/m Leak:{data.i_leak_ua:4.1f}uA Arc:{data.arc_energy_j:5.1f}J", fill=arc_col, font=f_sm)

    x = 2 * col_w + pad_x
    draw.text((x, _py(12)), f"LINK: {data.network.upper()} | FSM BETA: {data.beta:.2f}", fill=(140, 235, 175), font=f_md)
    draw.text((x, _py(40)), f"RTT:{data.rtt_ms:5.1f}ms Vid:{data.video_age_ms:4.0f}ms SNR:{data.snr_db:4.1f}dB", fill=(225, 232, 240), font=f_sm)
    _draw_bar(draw, (x, _py(68), x + col_w - _px(50), _py(86)), data.beta, (45, 195, 145))

    x = 3 * col_w + pad_x
    mad_col = (40, 200, 110) if data.min_metal_phase_m >= MAD_QCVN_22KV_M + 0.05 else ((240, 175, 30) if data.min_metal_phase_m >= MAD_QCVN_22KV_M else (235, 50, 50))
    draw.text((x, _py(10)), f"SHELL: {data.min_metal_phase_m:.2f}m (>={MAD_QCVN_22KV_M:.2f}m) Gnd:{data.min_metal_ground_m:.2f}m", fill=mad_col, font=f_sm)
    _draw_bar(draw, (x, _py(32), x + col_w - _px(40), _py(47)), data.min_metal_phase_m / 1.4, mad_col, marker_frac=MAD_QCVN_22KV_M / 1.4)

    if data.task == "clamp_install":
        draw.text((x, _py(53)), f"Clamp Torque: {data.clamp_nm:5.1f} / {CLAMP_TORQUE_NOMINAL_NM:.0f} N.m", fill=(225, 232, 240), font=f_sm)
        _draw_bar(draw, (x, _py(74), x + col_w - _px(40), _py(89)), data.clamp_nm / CLAMP_TORQUE_NOMINAL_NM, (90, 180, 255))
    else:
        draw.text((x, _py(53)), f"FCO Angle: {data.fco_deg:5.1f} deg (15 <-> 135)", fill=(225, 232, 240), font=f_sm)
        _draw_bar(draw, (x, _py(74), x + col_w - _px(40), _py(89)), (data.fco_deg - 15.0) / 120.0, (90, 180, 255))


def render_hud_frame(dual_rgb: np.ndarray, data: HUDFrameData, bar_height: int = 100) -> np.ndarray:
    """Add 2-camera corner labels + HUD strip below [H, W, 3] uint8 -> [H+bar_height, W, 3]."""
    from PIL import Image, ImageDraw

    h, w, _ = dual_rgb.shape
    canvas = np.zeros((h + bar_height, w, 3), dtype=np.uint8)
    canvas[:h, :, :] = dual_rgb
    canvas[h:, :, :] = (16, 19, 25)
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    sx = w / 1920.0
    f_sm = _load_font(max(12, int(round(15 * sx))))
    half_w = w // 2
    draw.line([(half_w, 0), (half_w, h)], fill=(40, 48, 60), width=max(2, int(round(2 * sx))))
    pad = int(round(12 * sx))
    top = int(round(10 * sx))
    _draw_pill(draw, pad, top, f"OVERVIEW CAM ({data.renderer_label})", f_sm, sx, min_w=248)
    _draw_pill(draw, half_w + pad, top, f"CLOSE-UP PHASE C ({data.renderer_label})", f_sm, sx, min_w=298)
    _draw_badges_and_strip(draw, w, h, bar_height, data)
    return np.asarray(img, dtype=np.uint8)


def render_quad_hud_frame(
    quad_rgb: np.ndarray,
    data: HUDFrameData,
    labels: Tuple[str, str, str, str] = ("OVERVIEW CAM", "CLOSE-UP PHASE C", "WRIST 5G POV", "GROUND-UP WIDE"),
    bar_height: int = 120,
) -> np.ndarray:
    """Add 2x2 camera labels, subtle wrist-POV crosshair reticle, and HUD strip below [H, W, 3]."""
    from PIL import Image, ImageDraw

    h, w, _ = quad_rgb.shape
    canvas = np.zeros((h + bar_height, w, 3), dtype=np.uint8)
    canvas[:h, :, :] = quad_rgb
    canvas[h:, :, :] = (16, 19, 25)
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    sx = w / 1920.0
    f_sm = _load_font(max(12, int(round(15 * sx))))
    half_w, half_h = w // 2, h // 2
    lw = max(2, int(round(2 * sx)))
    draw.line([(half_w, 0), (half_w, h)], fill=(35, 42, 54), width=lw)
    draw.line([(0, half_h), (w, half_h)], fill=(35, 42, 54), width=lw)

    pad = int(round(12 * sx))
    top = int(round(10 * sx))
    origins = [(pad, top), (half_w + pad, top), (pad, half_h + top), (half_w + pad, half_h + top)]
    for (ox, oy), lbl in zip(origins, labels):
        _draw_pill(draw, ox, oy, f"{lbl} ({data.renderer_label})", f_sm, sx, min_w=230)

    # Subtle open-center cyan crosshair reticle in the bottom-left WRIST 5G POV pane
    rcx, rcy = half_w // 2, half_h + (h - half_h) // 2
    gap, arm = int(round(12 * sx)), int(round(16 * sx))
    ret_col = (255, 165, 45) if data.arcing else (70, 225, 245)
    rw = max(1, int(round(2 * sx)))
    draw.line([(rcx - gap - arm, rcy), (rcx - gap, rcy)], fill=ret_col, width=rw)
    draw.line([(rcx + gap, rcy), (rcx + gap + arm, rcy)], fill=ret_col, width=rw)
    draw.line([(rcx, rcy - gap - arm), (rcx, rcy - gap)], fill=ret_col, width=rw)
    draw.line([(rcx, rcy + gap), (rcx, rcy + gap + arm)], fill=ret_col, width=rw)

    _draw_badges_and_strip(draw, w, h, bar_height, data)
    return np.asarray(img, dtype=np.uint8)
