"""Procedural tileable PBR textures, warning decals, and equirectangular HDRI sky map.

Uses only NumPy and Pillow (no external network downloads or GPU required), so assets can be
generated identically on the local laptop and on the remote NVIDIA Brev instance.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Late-afternoon sun direction (unit vector pointing FROM the scene TOWARD the sun, Z-up).
# Positioned ~45 deg above horizon between OverviewCam (+X,+Y) and CloseupCam (+X,-Y) so both
# cameras see richly lit front faces and crisp diagonal shadows without backlight glare.
_SUN_RAW = np.array([0.68, 0.18, 0.71], dtype=np.float64)
SUN_DIR_FROM: Tuple[float, float, float] = tuple((_SUN_RAW / np.linalg.norm(_SUN_RAW)).tolist())


def _smoothstep(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def _periodic_value_noise(size_h: int, size_w: int, grid_h: int, grid_w: int, rng: np.random.Generator) -> np.ndarray:
    """Seamless periodic 2D value noise in [0, 1] using smoothstep interpolation."""
    grid = rng.random((grid_h, grid_w), dtype=np.float32)
    ys = np.linspace(0.0, grid_h, size_h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, grid_w, size_w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32) % grid_h
    x0 = np.floor(xs).astype(np.int32) % grid_w
    y1 = (y0 + 1) % grid_h
    x1 = (x0 + 1) % grid_w
    fy = _smoothstep(ys - np.floor(ys))[:, None]
    fx = _smoothstep(xs - np.floor(xs))[None, :]

    c00 = grid[np.ix_(y0, x0)]
    c10 = grid[np.ix_(y0, x1)]
    c01 = grid[np.ix_(y1, x0)]
    c11 = grid[np.ix_(y1, x1)]
    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bot * fy


def _tileable_fbm(
    size: int,
    base_res: int = 8,
    octaves: int = 5,
    persistence: float = 0.52,
    seed: int = 0,
    size_w: int | None = None,
    base_w: int | None = None,
) -> np.ndarray:
    """Seamless periodic fractal Brownian motion normalized to [0, 1]."""
    w = size if size_w is None else size_w
    bw = base_res if base_w is None else base_w
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    gh, gw = base_res, bw
    for _ in range(octaves):
        acc += amp * _periodic_value_noise(size, w, min(gh, size), min(gw, w), rng)
        norm += amp
        amp *= persistence
        gh *= 2
        gw *= 2
    out = acc / max(norm, 1e-6)
    lo, hi = float(out.min()), float(out.max())
    if hi - lo > 1e-6:
        out = (out - lo) / (hi - lo)
    return out


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert periodic [0, 1] heightfield to OpenGL/USD tangent-space uint8 normal map."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = dy  # USD/OpenGL +Y points upward
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    n_rgb = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1)
    return np.clip((n_rgb * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def _save_rgb(path: str, arr_01: np.ndarray) -> None:
    u8 = np.clip(arr_01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, optimize=True)


def _save_gray(path: str, arr_01: np.ndarray) -> None:
    u8 = np.clip(arr_01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, optimize=True)


def _save_normal(path: str, height: np.ndarray, strength: float) -> None:
    Image.fromarray(_height_to_normal(height, strength=strength), mode="RGB").save(path, optimize=True)


def write_rgbe_hdr(path: str, rgb_linear: np.ndarray) -> None:
    """Write float32 linear RGB [H, W, 3] to uncompressed Radiance RGBE (.hdr)."""
    rgb = np.maximum(np.asarray(rgb_linear, dtype=np.float32), 0.0)
    h, w, c = rgb.shape
    if c != 3:
        raise ValueError(f"Expected [H, W, 3] array, got {rgb.shape}")
    brightest = np.max(rgb, axis=-1)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    mask = brightest >= 1e-32
    mant, exp = np.frexp(brightest[mask])
    scale = (mant * 256.0) / brightest[mask]
    rgbe[mask, 0] = np.clip(rgb[mask, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 1] = np.clip(rgb[mask, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 2] = np.clip(rgb[mask, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    # Prevent any scanline's first 4 bytes from accidentally matching the new-style RLE sentinel (2, 2, hi, lo).
    sentinel = (rgbe[:, 0, 0] == 2) & (rgbe[:, 0, 1] == 2) & ((rgbe[:, 0, 2] & 0x80) == 0)
    rgbe[sentinel, 0, 0] = 3
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rgbe.tobytes())


def read_rgbe_hdr(path: str) -> np.ndarray:
    """Read Radiance RGBE (.hdr), supporting both flat and new-style RLE scanlines."""
    with open(path, "rb") as f:
        raw = f.read()
    sep = raw.index(b"\n\n")
    rest = raw[sep + 2 :]
    nl = rest.index(b"\n")
    res_line = rest[:nl].decode("ascii").strip().split()
    if len(res_line) != 4 or res_line[0] != "-Y" or res_line[2] != "+X":
        raise ValueError(f"Unsupported HDR resolution line: {res_line}")
    h, w = int(res_line[1]), int(res_line[3])
    payload = memoryview(rest)[nl + 1 :]
    if len(payload) == h * w * 4 and not (
        8 <= w <= 0x7FFF and payload[0] == 2 and payload[1] == 2 and ((payload[2] << 8) | payload[3]) == w
    ):
        rgbe = np.frombuffer(payload, dtype=np.uint8).reshape((h, w, 4)).astype(np.float32)
    else:
        rgbe_u8 = np.empty((h, w, 4), dtype=np.uint8)
        pos = 0
        n_bytes = len(payload)
        for y in range(h):
            if pos + 4 > n_bytes:
                raise ValueError("Truncated HDR scanline")
            b0, b1, b2, b3 = payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]
            if b0 == 2 and b1 == 2 and (b2 & 0x80) == 0 and ((b2 << 8) | b3) == w:
                pos += 4
                for ch in range(4):
                    x = 0
                    while x < w:
                        code = payload[pos]
                        pos += 1
                        if code > 128:
                            cnt = code - 128
                            rgbe_u8[y, x : x + cnt, ch] = payload[pos]
                            pos += 1
                            x += cnt
                        else:
                            cnt = code
                            rgbe_u8[y, x : x + cnt, ch] = payload[pos : pos + cnt]
                            pos += cnt
                            x += cnt
            else:
                rgbe_u8[y] = np.frombuffer(payload[pos : pos + w * 4], dtype=np.uint8).reshape((w, 4))
                pos += w * 4
        rgbe = rgbe_u8.astype(np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    nz = rgbe[..., 3] > 0
    scale = np.ldexp(np.float32(1.0), rgbe[nz, 3].astype(np.int32) - (128 + 8))
    out[nz] = (rgbe[nz, :3] + 0.5) * scale[:, None]
    return out


def _generate_sky_hdr(path: str, width: int = 1024, height: int = 512) -> None:
    """Synthesize a clean, firefly-free outdoor daylight sky + layered cumulus clouds HDRI.

    Uses a gentle sun halo (peak ~3.2) instead of a tiny 1000+ spike so 16-24 spp Path Tracing
    remains noise-free while the analytical DistantLight provides sharp directional shadows.
    """
    u = (np.arange(width, dtype=np.float32) + 0.5) / width  # [0, 1]
    v = (np.arange(height, dtype=np.float32) + 0.5) / height  # 0 = zenith (+Z), 1 = nadir (-Z)
    theta = v[:, None] * math.pi  # polar angle from +Z
    phi = (u[None, :] - 0.5) * (2.0 * math.pi)  # azimuth

    sin_t = np.sin(theta)
    dx = sin_t * np.cos(phi)
    dy = sin_t * np.sin(phi)
    dz = np.cos(theta)  # +1 at top, 0 at horizon, -1 at bottom

    sx, sy, sz = (float(c) for c in SUN_DIR_FROM)
    cos_sun = np.clip(dx * sx + dy * sy + dz * sz, -1.0, 1.0)
    up_mask = np.clip(dz, 0.0, 1.0)

    # Crisp Rayleigh zenith-to-horizon gradient pushed low so elevated cameras (z ~ 10 m,
    # viewing 1..15 deg above the horizon) clearly see rich blue sky and scattered clouds.
    zenith = np.array([0.09, 0.28, 0.80], dtype=np.float32)
    mid_sky = np.array([0.22, 0.50, 0.92], dtype=np.float32)
    horizon = np.array([0.68, 0.80, 0.94], dtype=np.float32)
    t_mid = np.power(up_mask, 0.24)[..., None]
    t_zen = np.power(up_mask, 0.85)[..., None]
    sky = horizon * (1.0 - t_mid) + mid_sky * t_mid
    sky = sky * (1.0 - t_zen) + zenith * t_zen

    # Warm Mie forward-scattering glow around sun azimuth
    mie_wide = np.power(np.maximum(cos_sun, 0.0), 6.0) * 0.24
    mie_tight = np.power(np.maximum(cos_sun, 0.0), 48.0) * 0.85
    sun_halo = np.power(np.maximum(cos_sun, 0.0), 240.0) * 1.40
    warm_tint = np.array([1.08, 0.97, 0.82], dtype=np.float32)
    sky = sky + (mie_wide + mie_tight + sun_halo)[..., None] * warm_tint

    # Scattered soft cumulus clouds starting right above the horizon (dz in 0.02..0.90)
    c_base = _tileable_fbm(height, base_res=6, octaves=6, persistence=0.55, seed=101, size_w=width, base_w=12)
    c_detail = _tileable_fbm(height, base_res=16, octaves=4, persistence=0.50, seed=202, size_w=width, base_w=32)
    cloud_field = 0.70 * c_base + 0.30 * c_detail
    band = np.clip((dz - 0.015) / 0.075, 0.0, 1.0) * np.clip((0.94 - dz) / 0.20, 0.0, 1.0)
    density = np.clip((cloud_field - 0.45) / 0.25, 0.0, 1.0) * band
    density = _smoothstep(density)
    shade = np.clip(0.42 + 0.45 * c_detail + 0.32 * np.maximum(cos_sun, 0.0) - 0.24 * density, 0.25, 1.15)
    cloud_lit = np.array([1.75, 1.72, 1.66], dtype=np.float32)
    cloud_dark = np.array([0.56, 0.65, 0.80], dtype=np.float32)
    cloud_col = cloud_dark * (1.0 - shade[..., None]) + cloud_lit * shade[..., None]
    haze = np.clip(1.0 - np.power(up_mask, 0.22), 0.0, 1.0)[..., None] * 0.35
    cloud_col = cloud_col * (1.0 - haze) + horizon * haze
    sky = sky * (1.0 - density[..., None]) + cloud_col * density[..., None]

    # Subtle luminous horizon band
    hor_glow = np.exp(-np.abs(dz) * 22.0)[..., None] * 0.16
    sky = sky + hor_glow * np.array([0.96, 0.96, 0.94], dtype=np.float32)

    # Lower hemisphere muted outdoor ground bounce (no dark flat grey seam at horizon)
    down = np.clip(-dz, 0.0, 1.0)[..., None]
    gnd_hor = np.array([0.46, 0.56, 0.62], dtype=np.float32)
    gnd_nadir = np.array([0.11, 0.14, 0.10], dtype=np.float32)
    gnd = gnd_hor * (1.0 - np.power(down, 0.35)) + gnd_nadir * np.power(down, 0.35)

    blend = _smoothstep(np.clip((dz + 0.025) / 0.055, 0.0, 1.0))[..., None]
    rgb = gnd * (1.0 - blend) + sky * blend
    write_rgbe_hdr(path, rgb)


def _generate_danger_sign(path: str) -> None:
    """Create a crisp 256x256 yellow-black 22 kV high-voltage warning decal."""
    size = 256
    img = Image.new("RGB", (size, size), (235, 190, 18))
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, size - 7, size - 7], outline=(20, 20, 22), width=10)
    # Warning triangle
    tri = [(128, 28), (54, 152), (202, 152)]
    draw.polygon(tri, fill=(242, 202, 22), outline=(18, 18, 20))
    draw.line(tri + [tri[0]], fill=(18, 18, 20), width=10, joint="curve")
    # Lightning bolt
    bolt = [(134, 58), (104, 108), (126, 108), (114, 142), (154, 96), (130, 96)]
    draw.polygon(bolt, fill=(18, 18, 20))
    # Bottom dark banner + text
    draw.rectangle([18, 168, size - 19, size - 18], fill=(20, 20, 22))
    font_lg = None
    font_sm = None
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        if os.path.isfile(fp):
            font_lg = ImageFont.truetype(fp, 34)
            font_sm = ImageFont.truetype(fp, 18)
            break
    if font_lg is None:
        font_lg = ImageFont.load_default()
        font_sm = font_lg
    draw.text((128, 182), "DANGER", fill=(245, 62, 42), font=font_sm, anchor="mm")
    draw.text((128, 214), "22 kV", fill=(248, 210, 32), font=font_lg, anchor="mm")
    img.save(path, optimize=True)


def _generate_hazard_stripe(path: str) -> None:
    """Create a seamless 512x128 diagonal yellow-black hazard chevron stripe."""
    w, h = 512, 128
    xs = np.arange(w)[None, :]
    ys = np.arange(h)[:, None]
    stripe = (((xs + ys) // 32) % 2) == 0
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[stripe] = (232, 178, 18)
    rgb[~stripe] = (24, 26, 28)
    Image.fromarray(rgb, mode="RGB").save(path, optimize=True)


def _generate_leaf_clusters(out_dir: str, size: int = 512) -> None:
    """Create crisp alpha-cutout leafy twig branch cluster textures (3 natural green tints + shared mask).

    Background pixels outside the alpha mask are filled with dark leaf green (edge-bleed)
    so bilinear filtering in RTX Path Tracing never produces white or black fringe halos.
    """
    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    palettes = {
        "a": ((28, 52, 22), [(34, 68, 26), (48, 88, 34), (62, 108, 42), (40, 78, 30)]),  # deep lush green
        "b": ((38, 60, 22), [(52, 84, 30), (72, 108, 38), (92, 128, 48), (62, 96, 34)]),  # sunlit mid green
        "c": ((44, 56, 24), [(64, 80, 32), (84, 98, 40), (102, 114, 48), (74, 88, 36)]),  # warm olive green
    }
    imgs = {k: Image.new("RGB", (size, size), bg) for k, (bg, _) in palettes.items()}
    draws = {k: ImageDraw.Draw(im) for k, im in imgs.items()}

    cx = size // 2
    twigs = [
        ((cx, size - 20), (cx, 78), 7),
        ((cx, int(size * 0.78)), (int(size * 0.22), int(size * 0.56)), 4),
        ((cx, int(size * 0.74)), (int(size * 0.79), int(size * 0.52)), 4),
        ((cx, int(size * 0.56)), (int(size * 0.16), int(size * 0.32)), 4),
        ((cx, int(size * 0.52)), (int(size * 0.84), int(size * 0.29)), 4),
        ((cx, int(size * 0.36)), (int(size * 0.28), int(size * 0.14)), 3),
        ((cx, int(size * 0.34)), (int(size * 0.72), int(size * 0.13)), 3),
    ]
    for p0, p1, w in twigs:
        mdraw.line([p0, p1], fill=255, width=w)
        for d in draws.values():
            d.line([p0, p1], fill=(56, 42, 28), width=w)

    rng = np.random.default_rng(5150)

    def _draw_leaf(lx: float, ly: float, ang: float, length: float, width: float, shade_idx: int, bright: float) -> None:
        ca, sa = math.cos(ang), math.sin(ang)
        local = [
            (0.0, 0.0),
            (0.28 * length, -0.48 * width),
            (0.68 * length, -0.40 * width),
            (length, 0.0),
            (0.68 * length, 0.40 * width),
            (0.28 * length, 0.48 * width),
        ]
        poly = [(lx + px * ca - py * sa, ly + px * sa + py * ca) for px, py in local]
        mdraw.polygon(poly, fill=255)
        for k, (_, cols) in palettes.items():
            r, g, b = cols[shade_idx % len(cols)]
            col = (
                int(max(12, min(220, r * bright))),
                int(max(18, min(230, g * bright))),
                int(max(10, min(180, b * bright))),
            )
            draws[k].polygon(poly, fill=col)
            vein_col = (int(col[0] * 0.80), int(col[1] * 0.86), int(col[2] * 0.78))
            draws[k].line(
                [(lx + 0.1 * length * ca, ly + 0.1 * length * sa), (lx + 0.85 * length * ca, ly + 0.85 * length * sa)],
                fill=vein_col,
                width=1,
            )

    for (x0, y0), (x1, y1), _ in twigs:
        base_ang = math.atan2(y1 - y0, x1 - x0)
        for t in np.linspace(0.18, 1.0, 12):
            bx = x0 + (x1 - x0) * float(t)
            by = y0 + (y1 - y0) * float(t)
            for side in (-1.0, 1.0):
                ang = base_ang + side * float(rng.uniform(0.35, 1.15)) + float(rng.uniform(-0.18, 0.18))
                length = float(rng.uniform(34.0, 62.0)) * (0.72 + 0.35 * (1.0 - float(t) * 0.45))
                width = length * float(rng.uniform(0.36, 0.54))
                bright = float(rng.uniform(0.84, 1.16)) * (1.08 - 0.18 * (by / size))
                _draw_leaf(bx, by, ang, length, width, int(rng.integers(0, 4)), bright)

    mask.save(os.path.join(out_dir, "leaf_alpha.png"), optimize=True)
    for k, im in imgs.items():
        im.save(os.path.join(out_dir, f"leaf_albedo_{k}.png"), optimize=True)


def _generate_building_facade(path: str, tint: Tuple[float, float, float], seed: int, size: int = 512) -> None:
    """Create a realistic suburban/industrial plaster building facade with recessed windows & shutters."""
    plaster = _tileable_fbm(size, base_res=6, octaves=4, seed=seed)
    base = np.array(tint, dtype=np.float32)
    arr = np.clip(base * (0.86 + 0.22 * plaster[..., None]), 0.0, 1.0)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    arr *= 0.90 + 0.10 * np.clip(yy * 4.0, 0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    for fy in (176, 336):
        draw.rectangle([0, fy, size, fy + 16], fill=(120, 122, 118))
    rng = np.random.default_rng(seed + 9)
    for row_y in (48, 212):
        for col in range(4):
            wx0, wy0 = 32 + col * 120, row_y
            wx1, wy1 = wx0 + 68, wy0 + 96
            draw.rectangle([wx0 - 4, wy0 - 4, wx1 + 4, wy1 + 6], fill=(95, 98, 96))
            draw.rectangle([wx0, wy0, wx1, wy1], fill=(212, 214, 210))
            g_col = (28, 42, 56) if rng.random() > 0.25 else (48, 60, 72)
            draw.rectangle([wx0 + 6, wy0 + 6, wx1 - 6, wy1 - 6], fill=g_col)
            mx, my = (wx0 + wx1) // 2, (wy0 + wy1) // 2
            draw.line([(mx, wy0 + 4), (mx, wy1 - 4)], fill=(200, 202, 198), width=4)
            draw.line([(wx0 + 4, my), (wx1 - 4, my)], fill=(200, 202, 198), width=3)
            draw.rectangle([wx0 - 8, wy1 + 2, wx1 + 8, wy1 + 10], fill=(168, 168, 164))
    for col in (0, 2):
        dx0, dx1 = 40 + col * 120, 220 + col * 120
        draw.rectangle([dx0, 382, dx1, size - 2], fill=(72, 76, 80), outline=(45, 48, 52), width=3)
        for sy in range(392, size - 2, 12):
            draw.line([(dx0 + 2, sy), (dx1 - 2, sy)], fill=(56, 60, 64), width=2)
    img.save(path, optimize=True)


def generate_all_textures(out_dir: str, size: int = 512, preserve_cc0: bool = True) -> Dict[str, str]:
    """Generate all procedural PBR texture maps, decals, and the daylight HDRI sky."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Weathered spun concrete (BTLT 12 m pole & curbs)
    if not (preserve_cc0 and os.path.isfile(os.path.join(out_dir, ".cc0_concrete_ok"))):
        n_broad = _tileable_fbm(size, base_res=4, octaves=5, seed=11)
        n_fine = _tileable_fbm(size, base_res=32, octaves=4, seed=12)
        n_streak = _tileable_fbm(size, base_res=2, octaves=4, seed=13, base_w=20)
        speck = rng.normal(0.0, 0.035, (size, size)).astype(np.float32)
        h_conc = np.clip(0.45 * n_broad + 0.35 * n_fine + 0.20 * n_streak + speck, 0.0, 1.0)
        base_c = np.array([0.49, 0.49, 0.46], dtype=np.float32)
        stain_c = np.array([0.33, 0.34, 0.31], dtype=np.float32)
        alb_c = stain_c * (1.0 - h_conc[..., None]) + (base_c * 1.18) * h_conc[..., None]
        alb_c = np.clip(alb_c + speck[..., None] * 0.6, 0.18, 0.72)
        _save_rgb(os.path.join(out_dir, "concrete_albedo.png"), alb_c)
        _save_gray(os.path.join(out_dir, "concrete_roughness.png"), 0.78 + 0.18 * (1.0 - h_conc))
        _save_normal(os.path.join(out_dir, "concrete_normal.png"), h_conc, strength=2.6)

    # 2. Hot-dip galvanized steel (crossarms, braces, pedestal, brackets)
    g_spangle = _tileable_fbm(size, base_res=16, octaves=4, seed=21)
    g_patch = np.floor(g_spangle * 6.0) / 6.0  # faceted crystalline zinc spangle
    g_brush = _tileable_fbm(size, base_res=4, octaves=3, seed=22, base_w=64)
    g_patina = _tileable_fbm(size, base_res=4, octaves=4, seed=23)
    h_galv = np.clip(0.50 * g_patch + 0.30 * g_brush + 0.20 * g_patina, 0.0, 1.0)
    zinc_lo = np.array([0.46, 0.50, 0.54], dtype=np.float32)
    zinc_hi = np.array([0.70, 0.73, 0.76], dtype=np.float32)
    alb_g = zinc_lo * (1.0 - h_galv[..., None]) + zinc_hi * h_galv[..., None]
    _save_rgb(os.path.join(out_dir, "galv_steel_albedo.png"), alb_g)
    _save_gray(os.path.join(out_dir, "galv_steel_roughness.png"), 0.26 + 0.28 * g_patina)
    _save_normal(os.path.join(out_dir, "galv_steel_normal.png"), h_galv, strength=1.5)

    # 3. Dark weathered asphalt road
    if not (preserve_cc0 and os.path.isfile(os.path.join(out_dir, ".cc0_asphalt_ok"))):
        a_broad = _tileable_fbm(size, base_res=4, octaves=4, seed=31)
        a_grit = _tileable_fbm(size, base_res=64, octaves=3, seed=32)
        a_grain = rng.uniform(0.0, 1.0, (size, size)).astype(np.float32)
        h_asp = np.clip(0.30 * a_broad + 0.35 * a_grit + 0.35 * a_grain, 0.0, 1.0)
        asp_lo = np.array([0.09, 0.10, 0.11], dtype=np.float32)
        asp_hi = np.array([0.21, 0.22, 0.23], dtype=np.float32)
        alb_a = asp_lo * (1.0 - h_asp[..., None]) + asp_hi * h_asp[..., None]
        _save_rgb(os.path.join(out_dir, "asphalt_albedo.png"), alb_a)
        _save_gray(os.path.join(out_dir, "asphalt_roughness.png"), 0.70 + 0.26 * (1.0 - a_broad))
        _save_normal(os.path.join(out_dir, "asphalt_normal.png"), h_asp, strength=3.4)

    # 4. Muted roadside grass / earth
    if not (preserve_cc0 and os.path.isfile(os.path.join(out_dir, ".cc0_grass_ok"))):
        r_patch = _tileable_fbm(size, base_res=4, octaves=5, seed=41)
        r_blade = _tileable_fbm(size, base_res=48, octaves=3, seed=42)
        h_grs = np.clip(0.55 * r_patch + 0.45 * r_blade, 0.0, 1.0)
        soil = np.array([0.23, 0.20, 0.13], dtype=np.float32)
        grass_d = np.array([0.13, 0.20, 0.09], dtype=np.float32)
        grass_l = np.array([0.24, 0.31, 0.15], dtype=np.float32)
        alb_r = grass_d * (1.0 - r_blade[..., None]) + grass_l * r_blade[..., None]
        dry = np.clip((r_patch - 0.58) / 0.32, 0.0, 0.75)[..., None]
        alb_r = alb_r * (1.0 - dry) + soil * dry
        _save_rgb(os.path.join(out_dir, "grass_albedo.png"), alb_r)
        _save_gray(os.path.join(out_dir, "grass_roughness.png"), 0.85 + 0.13 * (1.0 - h_grs))
        _save_normal(os.path.join(out_dir, "grass_normal.png"), h_grs, strength=2.2)

    # 5. Glazed brown porcelain insulator
    p_glaze = _tileable_fbm(size // 2, base_res=6, octaves=4, seed=51)
    p_dust = _tileable_fbm(size // 2, base_res=16, octaves=3, seed=52)
    porc_lo = np.array([0.22, 0.07, 0.04], dtype=np.float32)
    porc_hi = np.array([0.36, 0.13, 0.08], dtype=np.float32)
    alb_p = porc_lo * (1.0 - p_glaze[..., None]) + porc_hi * p_glaze[..., None]
    _save_rgb(os.path.join(out_dir, "porcelain_albedo.png"), alb_p)
    _save_gray(os.path.join(out_dir, "porcelain_roughness.png"), 0.11 + 0.16 * p_dust)

    # 6. FRP yellow hotstick (subtle fiberglass weave)
    s_small = size // 2
    yy, xx = np.mgrid[0:s_small, 0:s_small].astype(np.float32)
    weave = 0.5 + 0.25 * np.sin(xx * 1.45) + 0.25 * np.sin(yy * 1.45)
    f_var = _tileable_fbm(s_small, base_res=8, octaves=3, seed=61)
    frp_lo = np.array([0.86, 0.56, 0.02], dtype=np.float32)
    frp_hi = np.array([0.98, 0.72, 0.05], dtype=np.float32)
    alb_f = frp_lo * (1.0 - f_var[..., None]) + frp_hi * f_var[..., None]
    alb_f = np.clip(alb_f * (0.985 + 0.025 * weave[..., None]), 0.0, 1.0)
    _save_rgb(os.path.join(out_dir, "frp_yellow_albedo.png"), alb_f)
    _save_gray(os.path.join(out_dir, "frp_yellow_roughness.png"), 0.18 + 0.14 * (0.5 * f_var + 0.5 * weave))

    # 7. FRP off-white aerial bucket
    b_var = _tileable_fbm(s_small, base_res=6, octaves=4, seed=71)
    b_scuff = _tileable_fbm(s_small, base_res=24, octaves=3, seed=72)
    alb_b = (0.76 + 0.12 * b_var - 0.04 * b_scuff)[..., None] * np.array([1.0, 1.0, 0.97], dtype=np.float32)
    _save_rgb(os.path.join(out_dir, "frp_bucket_albedo.png"), np.clip(alb_b, 0.62, 0.90))
    _save_gray(os.path.join(out_dir, "frp_bucket_roughness.png"), 0.28 + 0.20 * b_scuff)

    # 8. Tree bark (fissured vertical fallback; overridden by CC0 Poly Haven bark_brown_02 when fetched)
    if not (preserve_cc0 and os.path.isfile(os.path.join(out_dir, ".cc0_bark_ok"))):
        bk_vert = _tileable_fbm(size, base_res=4, octaves=5, seed=81, base_w=28)
        bk_fine = _tileable_fbm(size, base_res=32, octaves=3, seed=82)
        h_bark = np.clip(0.72 * bk_vert + 0.28 * bk_fine, 0.0, 1.0)
        bark_lo = np.array([0.11, 0.09, 0.07], dtype=np.float32)
        bark_hi = np.array([0.28, 0.23, 0.18], dtype=np.float32)
        _save_rgb(os.path.join(out_dir, "bark_albedo.png"), bark_lo * (1.0 - h_bark[..., None]) + bark_hi * h_bark[..., None])
        _save_gray(os.path.join(out_dir, "bark_roughness.png"), 0.84 + 0.14 * (1.0 - h_bark))
        _save_normal(os.path.join(out_dir, "bark_normal.png"), h_bark, strength=3.6)

    # 9. Alpha-cutout leaf clusters & building facades
    _generate_leaf_clusters(out_dir, size=512)
    _generate_building_facade(os.path.join(out_dir, "facade_a.png"), (0.74, 0.72, 0.67), seed=91)
    _generate_building_facade(os.path.join(out_dir, "facade_b.png"), (0.62, 0.66, 0.68), seed=92)

    # 10. Decals & HDRI sky (preserve cached CC0 sky if already fetched)
    _generate_danger_sign(os.path.join(out_dir, "danger_22kv.png"))
    _generate_hazard_stripe(os.path.join(out_dir, "hazard_stripe.png"))
    if not (preserve_cc0 and os.path.isfile(os.path.join(out_dir, ".cc0_sky_ok"))):
        _generate_sky_hdr(os.path.join(out_dir, "sky_daylight.hdr"), width=1024, height=512)

    return {fn: os.path.join(out_dir, fn) for fn in sorted(os.listdir(out_dir))}
