#!/usr/bin/env python3
"""Generate 1:1 scale 3D USD ASCII (.usda) assets and procedural PBR textures without pxr.

Outputs in `assets/textures/`:
- Tileable PBR maps (albedo/roughness/normal) for spun concrete, galvanized steel, asphalt,
  roadside grass, glazed porcelain, yellow FRP hotstick, off-white FRP bucket.
- Warning decals (`danger_22kv.png`, `hazard_stripe.png`) and daylight HDRI (`sky_daylight.hdr`).

Outputs in `assets/usd/`:
- `pole_22kv.usda`: 12 m spun concrete pole (10.2 m above ground), bolted steel crossarms & braces,
  lathed 5-shed 24 kV porcelain insulators, 3 ACSR-120/19 conductors (flat in the working zone,
  smooth catenary sag outward), lathed 7-shed FCO assemblies, curved jumpers, FRP insulated bucket
  + pedestal + detailed utility bucket truck, and wireframe MAD safety zone rings (QCVN 25:2025/BCT).
- `hotline_clamp.usda`: 22 kV hotline tap clamp with C-jaw, eye-bolt ring, and curved tap lead.
- `fco_fuse_tube_c.usda`: Phase C FCO fuse tube with brass ferrules & torus pull-ring (hinge origin).
- `frp_hotstick.usda`: 0.82 m FRP insulated hotstick (IEC 60855-1, guard band & hook head).
- `arc_flash.usda`: Glowing arc core + forked plasma tendrils + halo + physical `SphereLight`.
- `env_outdoor.usda`: Camera-only outdoor corridor (asphalt road, curbs, markings, grass verges,
  neighboring poles at x = +/-22, +/-44 m, sagged continuation lines, distant treeline & buildings).
- `hv22kv_full_scene.usda`: Combined stage file for direct opening in the Isaac Sim GUI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import (
    ASSETS_CAD_DIR,
    ASSETS_CC0_DIR,
    ASSETS_TEX_DIR,
    ASSETS_USD_DIR,
    BUCKET_CENTER_XY,
    BUCKET_FLOOR_Z,
    BUCKET_SIZE_XYZ,
    CLAMP_MASS_KG,
    CLAMP_TARGET_POS,
    CONDUCTOR_RADIUS_M,
    CONDUCTOR_SPAN_HALF_X,
    CONDUCTOR_YZ,
    FCO_ANGLE_CLOSED_RAD,
    FCO_HINGE_X,
    FCO_HINGE_Z,
    FCO_PHASE_Y,
    FCO_TUBE_LEN_M,
    FCO_TUBE_MASS_KG,
    FCO_TUBE_RADIUS_M,
    FCO_XARM_LEN_Y,
    FCO_XARM_SECTION,
    FCO_XARM_X,
    FCO_XARM_Z,
    INSULATOR_BASES,
    INSULATOR_HEIGHT_M,
    INSULATOR_RADIUS_M,
    MAD_QCVN_22KV_M,
    MAIN_XARM_LEN_Y,
    MAIN_XARM_SECTION,
    MAIN_XARM_X,
    MAIN_XARM_Z,
    PHASE_COLORS_RGB,
    PHASE_NAMES,
    POLE_HEIGHT_M,
    POLE_R_BASE_M,
    POLE_R_TOP_M,
    ROBOT_BASE_POS,
    TOOL_LENGTH_M,
    TOOL_MASS_KG,
    TOOL_RADIUS_M,
    fco_ring_pos,
)
from hv22kv.viz.textures import generate_all_textures

USD_HEADER = """#usda 1.0
(
    defaultPrim = "{default_prim}"
    metersPerUnit = 1.0
    upAxis = "Z"
)
"""

POLE_SPAN_M = 22.0
WORK_FLAT_HALF_X = 1.80


def _conductor_z(x: float, cz: float) -> float:
    """Piecewise smooth catenary height: strictly flat in |x| <= 1.8 m (exact clamp contact)."""
    ax = abs(x)
    if ax <= WORK_FLAT_HALF_X:
        return cz
    if ax <= POLE_SPAN_M:
        u = (ax - WORK_FLAT_HALF_X) / (POLE_SPAN_M - WORK_FLAT_HALF_X)
        return cz - 0.50 * (4.0 * u * (1.0 - u)) ** 1.5
    u = ((ax - POLE_SPAN_M) % POLE_SPAN_M) / POLE_SPAN_M
    if min(u, 1.0 - u) < 1e-6:
        u = 0.0
    return cz - 0.54 * (4.0 * u * (1.0 - u)) ** 1.4


def _has_cad(filename: str, cad_dir: str = ASSETS_CAD_DIR) -> bool:
    """Return True when a Blender-exported CAD `.usdc` asset exists on disk."""
    return os.path.isfile(os.path.join(cad_dir, filename))


def _cad_instance(
    name: str,
    rel_usd: str,
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz: Optional[Tuple[float, float, float]] = None,
    instanceable: bool = True,
) -> str:
    """Emit a referenced (optionally instanceable) Xform wrapping a Z-up meter CAD `.usdc`."""
    meta = ["instanceable = true"] if instanceable else []
    meta.append(f"prepend references = @{rel_usd}@")
    meta_str = "\n            ".join(meta)
    ops: List[str] = []
    lines: List[str] = []
    if pos != (0.0, 0.0, 0.0):
        lines.append(f"            double3 xformOp:translate = ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})")
        ops.append('"xformOp:translate"')
    if rot_xyz is not None and rot_xyz != (0.0, 0.0, 0.0):
        lines.append(f"            float3 xformOp:rotateXYZ = ({rot_xyz[0]:.2f}, {rot_xyz[1]:.2f}, {rot_xyz[2]:.2f})")
        ops.append('"xformOp:rotateXYZ"')
    if ops:
        lines.append(f'            uniform token[] xformOpOrder = [{", ".join(ops)}]')
        body = "\n".join(lines)
        return f"""
        def Xform "{name}" (
            {meta_str}
        )
        {{
{body}
        }}"""
    return f"""
        def Xform "{name}" (
            {meta_str}
        ) {{}}"""


def _cc0_instance(
    name: str,
    rel_usda: str,
    pos: Tuple[float, float, float],
    scale_xyz: Tuple[float, float, float],
    yaw_deg: float = 0.0,
) -> str:
    """Emit an instanceable Xform referencing an aligned Z-up Poly Haven CC0 `.usda` wrapper."""
    return f"""
        def Xform "{name}" (
            instanceable = true
            prepend references = @{rel_usda}@
        )
        {{
            double3 xformOp:translate = ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})
            float3 xformOp:rotateXYZ = (0.0, 0.0, {yaw_deg:.1f})
            float3 xformOp:scale = ({scale_xyz[0]:.4f}, {scale_xyz[1]:.4f}, {scale_xyz[2]:.4f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
        }}"""


def _load_cc0_manifest(cc0_dir: str = ASSETS_CC0_DIR) -> Dict[str, dict]:
    """Load `manifest.json` from `cc0_dir`, keeping only entries with existing aligned `.usda` wrappers."""
    manifest_path = os.path.join(cc0_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    valid: Dict[str, dict] = {}
    if isinstance(raw, dict):
        for aid, info in raw.items():
            if not isinstance(info, dict):
                continue
            aligned = info.get("aligned")
            size_xyz = info.get("size_xyz")
            if (
                isinstance(aligned, str)
                and os.path.isfile(os.path.join(cc0_dir, aligned))
                and isinstance(size_xyz, list)
                and len(size_xyz) == 3
                and float(size_xyz[2]) > 1e-4
            ):
                valid[str(aid)] = info
    return valid


def _mat(
    name: str,
    rgb: Tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.55,
    opacity: float = 1.0,
    emissive: Optional[Tuple[float, float, float]] = None,
    ior: Optional[float] = None,
    albedo_tex: Optional[str] = None,
    rough_tex: Optional[str] = None,
    normal_tex: Optional[str] = None,
    alpha_tex: Optional[str] = None,
    opacity_threshold: float = 0.0,
    wrap_mode: str = "repeat",
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.08,
) -> str:
    """Emit a UsdPreviewSurface material with optional PBR UsdUVTexture maps & alpha cutout."""
    r, g, b = rgb
    lines = [
        f'                uniform token info:id = "UsdPreviewSurface"',
    ]
    sub_shaders: List[str] = []
    has_tex = any((albedo_tex, rough_tex, normal_tex, alpha_tex))
    if has_tex:
        sub_shaders.append(
            """
            def Shader "STReader"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }"""
        )

    if albedo_tex:
        lines.append(f"                color3f inputs:diffuseColor.connect = <../AlbedoTex.outputs:rgb>")
        sub_shaders.append(
            f"""
            def Shader "AlbedoTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../textures/{albedo_tex}@
                token inputs:sourceColorSpace = "sRGB"
                token inputs:wrapS = "{wrap_mode}"
                token inputs:wrapT = "{wrap_mode}"
                float4 inputs:fallback = ({r:.3f}, {g:.3f}, {b:.3f}, 1.0)
                float2 inputs:st.connect = <../STReader.outputs:result>
                float3 outputs:rgb
            }}"""
        )
    else:
        lines.append(f"                color3f inputs:diffuseColor = ({r:.3f}, {g:.3f}, {b:.3f})")

    lines.append(f"                float inputs:metallic = {metallic:.2f}")

    if rough_tex:
        lines.append(f"                float inputs:roughness.connect = <../RoughTex.outputs:r>")
        sub_shaders.append(
            f"""
            def Shader "RoughTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../textures/{rough_tex}@
                token inputs:sourceColorSpace = "raw"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float4 inputs:fallback = ({roughness:.3f}, {roughness:.3f}, {roughness:.3f}, 1.0)
                float2 inputs:st.connect = <../STReader.outputs:result>
                float outputs:r
            }}"""
        )
    else:
        lines.append(f"                float inputs:roughness = {roughness:.2f}")

    if normal_tex:
        lines.append(f"                normal3f inputs:normal.connect = <../NormalTex.outputs:rgb>")
        sub_shaders.append(
            f"""
            def Shader "NormalTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../textures/{normal_tex}@
                token inputs:sourceColorSpace = "raw"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float4 inputs:scale = (2.0, 2.0, 2.0, 1.0)
                float4 inputs:bias = (-1.0, -1.0, -1.0, 0.0)
                float4 inputs:fallback = (0.0, 0.0, 1.0, 1.0)
                float2 inputs:st.connect = <../STReader.outputs:result>
                float3 outputs:rgb
            }}"""
        )

    if clearcoat > 0.0:
        lines.append(f"                float inputs:clearcoat = {clearcoat:.2f}")
        lines.append(f"                float inputs:clearcoatRoughness = {clearcoat_roughness:.2f}")

    if alpha_tex:
        lines.append("                float inputs:opacity.connect = <../AlphaTex.outputs:r>")
        if opacity_threshold > 0.0:
            lines.append(f"                float inputs:opacityThreshold = {opacity_threshold:.2f}")
        sub_shaders.append(
            f"""
            def Shader "AlphaTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../textures/{alpha_tex}@
                token inputs:sourceColorSpace = "raw"
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"
                float4 inputs:fallback = (0.0, 0.0, 0.0, 1.0)
                float2 inputs:st.connect = <../STReader.outputs:result>
                float outputs:r
            }}"""
        )
    elif opacity < 1.0:
        lines.append(f"                float inputs:opacity = {opacity:.3f}")
        eff_ior = 1.0 if ior is None else ior
        lines.append(f"                float inputs:ior = {eff_ior:.2f}")
    elif ior is not None:
        lines.append(f"                float inputs:ior = {ior:.2f}")

    if emissive is not None:
        er, eg, eb = emissive
        lines.append(f"                color3f inputs:emissiveColor = ({er:.3f}, {eg:.3f}, {eb:.3f})")

    lines.append("                token outputs:surface")
    shader_body = "\n".join(lines)
    extras = "".join(sub_shaders)
    return f"""
        def Material "{name}"
        {{
            token outputs:surface.connect = <Shader.outputs:surface>
            def Shader "Shader"
            {{
{shader_body}
            }}{extras}
        }}"""


def _box_mesh(
    name: str,
    pos: Tuple[float, float, float],
    size: Tuple[float, float, float],
    mat_path: str,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    tile_m: float = 1.0,
    collider: bool = True,
    uv_stretch: bool = False,
) -> str:
    """UV-mapped box mesh with outward CCW normals and world-space metric tiling (or [0,1] decal UV)."""
    sx, sy, sz = size
    pts = [
        (-0.5, -0.5, -0.5),
        (0.5, -0.5, -0.5),
        (0.5, 0.5, -0.5),
        (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5),
        (0.5, -0.5, 0.5),
        (0.5, 0.5, 0.5),
        (-0.5, 0.5, 0.5),
    ]
    # (vertex indices CCW outward, face width, face height, outward normal)
    faces = [
        ([0, 3, 2, 1], sx, sy, (0.0, 0.0, -1.0)),  # -Z
        ([4, 5, 6, 7], sx, sy, (0.0, 0.0, 1.0)),   # +Z
        ([0, 1, 5, 4], sx, sz, (0.0, -1.0, 0.0)),  # -Y
        ([2, 3, 7, 6], sx, sz, (0.0, 1.0, 0.0)),   # +Y
        ([3, 0, 4, 7], sy, sz, (-1.0, 0.0, 0.0)),  # -X
        ([1, 2, 6, 5], sy, sz, (1.0, 0.0, 0.0)),   # +X
    ]
    idx: List[int] = []
    uvs: List[Tuple[float, float]] = []
    norms: List[Tuple[float, float, float]] = []
    tm = max(tile_m, 1e-4)
    for fv, fw, fh, n in faces:
        idx.extend(fv)
        su = 1.0 if uv_stretch else fw / tm
        sv = 1.0 if uv_stretch else fh / tm
        uvs.extend([(0.0, 0.0), (su, 0.0), (su, sv), (0.0, sv)])
        norms.extend([n, n, n, n])

    schemas = (
        '["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]'
        if collider
        else '["MaterialBindingAPI"]'
    )
    approx = '\n            uniform token physics:approximation = "convexHull"' if collider else ""
    pts_str = ", ".join(f"({x:.3f}, {y:.3f}, {z:.3f})" for x, y, z in pts)
    uv_str = ", ".join(f"({u:.3f}, {v:.3f})" for u, v in uvs)
    n_str = ", ".join(f"({x:.1f}, {y:.1f}, {z:.1f})" for x, y, z in norms)
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = {schemas}
        )
        {{{approx}
            float3[] extent = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]
            double3 xformOp:translate = ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})
            float3 xformOp:rotateXYZ = ({rot_xyz[0]:.2f}, {rot_xyz[1]:.2f}, {rot_xyz[2]:.2f})
            float3 xformOp:scale = ({sx:.4f}, {sy:.4f}, {sz:.4f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
            rel material:binding = <{mat_path}>
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [{", ".join(map(str, idx))}]
            point3f[] points = [{pts_str}]
            normal3f[] normals = [{n_str}] (
                interpolation = "faceVarying"
            )
            texCoord2f[] primvars:st = [{uv_str}] (
                interpolation = "faceVarying"
            )
        }}"""


def _revolve_mesh(
    name: str,
    profile_rz: Sequence[Tuple[float, float]],
    n_seg: int,
    pos: Tuple[float, float, float],
    mat_path: str,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    uv_u: float = 2.0,
    uv_v: float = 4.0,
    cap_ends: bool = True,
    collider: bool = False,
) -> str:
    """Lathed surface of revolution around +Z with seamless face-varying UVs."""
    n_p = len(profile_rz)
    pts: List[Tuple[float, float, float]] = []
    arc = [0.0]
    for k in range(1, n_p):
        dr = profile_rz[k][0] - profile_rz[k - 1][0]
        dz = profile_rz[k][1] - profile_rz[k - 1][1]
        arc.append(arc[-1] + math.hypot(dr, dz))
    tot_arc = max(arc[-1], 1e-6)
    v_coords = [a / tot_arc * uv_v for a in arc]

    angles = [2.0 * math.pi * i / n_seg for i in range(n_seg)]
    for r, z in profile_rz:
        for a in angles:
            pts.append((r * math.cos(a), r * math.sin(a), z))

    counts: List[int] = []
    idx: List[int] = []
    uvs: List[Tuple[float, float]] = []
    for k in range(n_p - 1):
        v0, v1 = v_coords[k], v_coords[k + 1]
        for i in range(n_seg):
            i_next = (i + 1) % n_seg
            u0 = (i / n_seg) * uv_u
            u1 = ((i + 1) / n_seg) * uv_u
            counts.append(4)
            idx.extend([
                k * n_seg + i,
                k * n_seg + i_next,
                (k + 1) * n_seg + i_next,
                (k + 1) * n_seg + i,
            ])
            uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    if cap_ends:
        r_bot, z_bot = profile_rz[0]
        r_top, z_top = profile_rz[-1]
        if r_bot > 1e-4:
            c_bot = len(pts)
            pts.append((0.0, 0.0, z_bot))
            for i in range(n_seg):
                j = (i + 1) % n_seg
                counts.append(3)
                idx.extend([c_bot, j, i])
                uvs.extend([(0.5, 0.5), (0.5 + 0.5 * math.cos(angles[j]), 0.5 + 0.5 * math.sin(angles[j])),
                            (0.5 + 0.5 * math.cos(angles[i]), 0.5 + 0.5 * math.sin(angles[i]))])
        if r_top > 1e-4:
            c_top = len(pts)
            pts.append((0.0, 0.0, z_top))
            off = (n_p - 1) * n_seg
            for i in range(n_seg):
                j = (i + 1) % n_seg
                counts.append(3)
                idx.extend([c_top, off + i, off + j])
                uvs.extend([(0.5, 0.5), (0.5 + 0.5 * math.cos(angles[i]), 0.5 + 0.5 * math.sin(angles[i])),
                            (0.5 + 0.5 * math.cos(angles[j]), 0.5 + 0.5 * math.sin(angles[j]))])

    arr = np.asarray(pts, dtype=np.float64)
    pmin, pmax = arr.min(axis=0), arr.max(axis=0)
    schemas = (
        '["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]'
        if collider
        else '["MaterialBindingAPI"]'
    )
    approx = '\n            uniform token physics:approximation = "convexHull"' if collider else ""
    pts_str = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in pts)
    uv_str = ", ".join(f"({u:.3f}, {v:.3f})" for u, v in uvs)
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = {schemas}
        )
        {{{approx}
            float3[] extent = [({pmin[0]:.4f}, {pmin[1]:.4f}, {pmin[2]:.4f}), ({pmax[0]:.4f}, {pmax[1]:.4f}, {pmax[2]:.4f})]
            double3 xformOp:translate = ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})
            float3 xformOp:rotateXYZ = ({rot_xyz[0]:.2f}, {rot_xyz[1]:.2f}, {rot_xyz[2]:.2f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
            rel material:binding = <{mat_path}>
            int[] faceVertexCounts = [{", ".join(map(str, counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, idx))}]
            point3f[] points = [{pts_str}]
            texCoord2f[] primvars:st = [{uv_str}] (
                interpolation = "faceVarying"
            )
        }}"""


def _tube_along_points(
    name: str,
    points_xyz: Sequence[Tuple[float, float, float]],
    radius: float,
    mat_path: str,
    n_seg: int = 8,
) -> str:
    """Swept non-colliding tube along a 3D polyline using twist-free parallel transport frames."""
    spine = [np.asarray(p, dtype=np.float64) for p in points_xyz]
    n_s = len(spine)
    tangents: List[np.ndarray] = []
    for k in range(n_s):
        if k == 0:
            t = spine[1] - spine[0]
        elif k == n_s - 1:
            t = spine[-1] - spine[-2]
        else:
            t = spine[k + 1] - spine[k - 1]
        nrm = float(np.linalg.norm(t))
        tangents.append(t / max(nrm, 1e-9))

    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n_vec = np.cross(tangents[0], ref)
    n_vec /= max(float(np.linalg.norm(n_vec)), 1e-9)
    b_vec = np.cross(tangents[0], n_vec)

    angles = [2.0 * math.pi * i / n_seg for i in range(n_seg)]
    pts: List[np.ndarray] = []
    for k in range(n_s):
        if k > 0:
            t_prev, t_cur = tangents[k - 1], tangents[k]
            axis = np.cross(t_prev, t_cur)
            an = float(np.linalg.norm(axis))
            if an > 1e-8:
                axis /= an
                ang = math.acos(float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0)))
                c, s = math.cos(ang), math.sin(ang)
                n_vec = n_vec * c + np.cross(axis, n_vec) * s + axis * float(np.dot(axis, n_vec)) * (1.0 - c)
                n_vec /= max(float(np.linalg.norm(n_vec)), 1e-9)
                b_vec = np.cross(t_cur, n_vec)
        for a in angles:
            pts.append(spine[k] + radius * (math.cos(a) * n_vec + math.sin(a) * b_vec))

    counts: List[int] = []
    idx: List[int] = []
    for k in range(n_s - 1):
        for i in range(n_seg):
            j = (i + 1) % n_seg
            counts.append(4)
            idx.extend([k * n_seg + i, k * n_seg + j, (k + 1) * n_seg + j, (k + 1) * n_seg + i])

    arr = np.asarray(pts, dtype=np.float64)
    pmin, pmax = arr.min(axis=0), arr.max(axis=0)
    pts_str = ", ".join(f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in pts)
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform bool doubleSided = true
            float3[] extent = [({pmin[0]:.4f}, {pmin[1]:.4f}, {pmin[2]:.4f}), ({pmax[0]:.4f}, {pmax[1]:.4f}, {pmax[2]:.4f})]
            rel material:binding = <{mat_path}>
            int[] faceVertexCounts = [{", ".join(map(str, counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, idx))}]
            point3f[] points = [{pts_str}]
        }}"""


def _cyl(
    name: str,
    pos: Tuple[float, float, float],
    radius: float,
    height: float,
    axis: str,
    mat_path: str,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    collider: bool = True,
) -> str:
    schemas = '["MaterialBindingAPI", "PhysicsCollisionAPI"]' if collider else '["MaterialBindingAPI"]'
    return f"""
        def Cylinder "{name}" (
            prepend apiSchemas = {schemas}
        )
        {{
            uniform token axis = "{axis}"
            double radius = {radius:.5f}
            double height = {height:.4f}
            double3 xformOp:translate = ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})
            float3 xformOp:rotateXYZ = ({rot_xyz[0]:.2f}, {rot_xyz[1]:.2f}, {rot_xyz[2]:.2f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
            rel material:binding = <{mat_path}>
        }}"""


def _sphere(name: str, pos: Tuple[float, float, float], radius: float, mat_path: str, scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> str:
    return f"""
        def Sphere "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double radius = {radius:.4f}
            double3 xformOp:translate = ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})
            float3 xformOp:scale = ({scale[0]:.3f}, {scale[1]:.3f}, {scale[2]:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
            rel material:binding = <{mat_path}>
        }}"""


def _seg_cyl(
    name: str,
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    radius: float,
    mat_path: str,
    collider: bool = True,
) -> str:
    v0 = np.array(p0, dtype=np.float64)
    v1 = np.array(p1, dtype=np.float64)
    mid = 0.5 * (v0 + v1)
    d = v1 - v0
    h = float(np.linalg.norm(d))
    u = d / max(h, 1e-9)
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, u)
    cn = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(z, u), -1.0, 1.0))
    if cn < 1e-8:
        qw, qx, qy, qz = (1.0, 0.0, 0.0, 0.0) if dot > 0 else (0.0, 1.0, 0.0, 0.0)
    else:
        ang = math.acos(dot)
        ax = cross / cn
        s = math.sin(0.5 * ang)
        qw, qx, qy, qz = math.cos(0.5 * ang), ax[0] * s, ax[1] * s, ax[2] * s
    schemas = '["MaterialBindingAPI", "PhysicsCollisionAPI"]' if collider else '["MaterialBindingAPI"]'
    return f"""
        def Cylinder "{name}" (
            prepend apiSchemas = {schemas}
        )
        {{
            uniform token axis = "Z"
            double radius = {radius:.5f}
            double height = {h:.4f}
            double3 xformOp:translate = ({mid[0]:.4f}, {mid[1]:.4f}, {mid[2]:.4f})
            quatf xformOp:orient = ({qw:.5f}, {qx:.5f}, {qy:.5f}, {qz:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
            rel material:binding = <{mat_path}>
        }}"""


def _torus_ring_mesh(
    name: str,
    center: Tuple[float, float, float],
    major_r: float,
    minor_r: float,
    normal_axis: str,
    mat_path: str,
    n_major: int = 40,
    n_minor: int = 6,
) -> str:
    """Thin non-colliding torus ring mesh (used for MAD safety rings, pull-rings, and eye-bolts)."""
    cx, cy, cz = center
    if normal_axis == "X":
        u, v, n = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    elif normal_axis == "Y":
        u, v, n = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
    else:
        u, v, n = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    c = np.array([cx, cy, cz], dtype=np.float64)
    pts: List[np.ndarray] = []
    for i in range(n_major):
        th = 2.0 * math.pi * i / n_major
        radial = math.cos(th) * u + math.sin(th) * v
        ring_c = c + major_r * radial
        for j in range(n_minor):
            ph = 2.0 * math.pi * j / n_minor
            pts.append(ring_c + minor_r * (math.cos(ph) * radial + math.sin(ph) * n))

    arr = np.asarray(pts, dtype=np.float64)
    pmin, pmax = arr.min(axis=0), arr.max(axis=0)
    counts: List[int] = []
    idx: List[int] = []
    for i in range(n_major):
        i_next = (i + 1) % n_major
        for j in range(n_minor):
            j_next = (j + 1) % n_minor
            counts.append(4)
            idx.extend([
                i * n_minor + j,
                i_next * n_minor + j,
                i_next * n_minor + j_next,
                i * n_minor + j_next,
            ])

    pts_str = ", ".join(f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in pts)
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform bool doubleSided = true
            float3[] extent = [({pmin[0]:.4f}, {pmin[1]:.4f}, {pmin[2]:.4f}), ({pmax[0]:.4f}, {pmax[1]:.4f}, {pmax[2]:.4f})]
            rel material:binding = <{mat_path}>
            int[] faceVertexCounts = [{", ".join(map(str, counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, idx))}]
            point3f[] points = [{pts_str}]
        }}"""


def _pin_insulator_profile(h: float, r_max: float) -> List[Tuple[float, float]]:
    """Realistic 24 kV 4-shed glazed porcelain pin insulator profile (r, z)."""
    return [
        (0.022, 0.000 * h),
        (0.036, 0.080 * h),
        (r_max * 1.04, 0.200 * h),
        (r_max * 1.00, 0.255 * h),
        (0.038, 0.305 * h),
        (r_max * 0.94, 0.435 * h),
        (r_max * 0.90, 0.485 * h),
        (0.036, 0.535 * h),
        (r_max * 0.82, 0.660 * h),
        (r_max * 0.78, 0.705 * h),
        (0.034, 0.755 * h),
        (r_max * 0.64, 0.865 * h),
        (0.032, 0.920 * h),
        (0.044, 0.965 * h),
        (0.026, 1.000 * h),
    ]


def _fco_insulator_profile(h: float = 0.32) -> List[Tuple[float, float]]:
    """Alternating 7-shed 24 kV silicone-polymer FCO insulator profile (r, z)."""
    pts: List[Tuple[float, float]] = [(0.022, -0.5 * h), (0.028, -0.44 * h)]
    n_sheds = 7
    for k in range(n_sheds):
        zc = -0.36 * h + (0.72 * h) * (k / (n_sheds - 1))
        rs = 0.056 if k % 2 == 0 else 0.046
        pts.extend([
            (0.025, zc - 0.020),
            (rs, zc - 0.004),
            (rs * 0.96, zc + 0.006),
            (0.025, zc + 0.018),
        ])
    pts.extend([(0.028, 0.44 * h), (0.022, 0.5 * h)])
    return pts


def _pole_r_at_z(z: float) -> float:
    return POLE_R_BASE_M + (POLE_R_TOP_M - POLE_R_BASE_M) * (z / POLE_HEIGHT_M)


def write_pole_usd(path: str) -> None:
    parts: List[str] = [USD_HEADER.format(default_prim="Pole22kV")]
    parts.append('def Xform "Pole22kV"\n{\n    def Scope "Looks"\n    {')
    parts.append(_mat("Concrete", (0.50, 0.50, 0.47), roughness=0.86,
                      albedo_tex="concrete_albedo.png", rough_tex="concrete_roughness.png", normal_tex="concrete_normal.png"))
    parts.append(_mat("GalvSteel", (0.60, 0.63, 0.66), metallic=0.86, roughness=0.36,
                      albedo_tex="galv_steel_albedo.png", rough_tex="galv_steel_roughness.png", normal_tex="galv_steel_normal.png"))
    parts.append(_mat("DarkSteel", (0.20, 0.22, 0.25), metallic=0.82, roughness=0.44))
    parts.append(_mat("Brass", (0.86, 0.68, 0.22), metallic=0.90, roughness=0.22))
    parts.append(_mat("Porcelain", (0.30, 0.11, 0.06), metallic=0.02, roughness=0.16, clearcoat=0.68, clearcoat_roughness=0.06,
                      albedo_tex="porcelain_albedo.png", rough_tex="porcelain_roughness.png"))
    parts.append(_mat("PolymerGrey", (0.64, 0.68, 0.72), metallic=0.0, roughness=0.38, clearcoat=0.15))
    parts.append(_mat("FRPBucket", (0.84, 0.85, 0.82), metallic=0.0, roughness=0.34, clearcoat=0.25,
                      albedo_tex="frp_bucket_albedo.png", rough_tex="frp_bucket_roughness.png"))
    parts.append(_mat("FRPBoom", (0.92, 0.54, 0.05), metallic=0.0, roughness=0.28, clearcoat=0.35))
    parts.append(_mat("TruckWhite", (0.88, 0.89, 0.88), metallic=0.08, roughness=0.26, clearcoat=0.55))
    parts.append(_mat("TruckBlue", (0.10, 0.26, 0.52), metallic=0.28, roughness=0.30, clearcoat=0.55))
    parts.append(_mat("CabGlass", (0.06, 0.10, 0.14), metallic=0.15, roughness=0.06, clearcoat=0.90))
    parts.append(_mat("RubberTire", (0.08, 0.08, 0.09), metallic=0.0, roughness=0.88))
    parts.append(_mat("AmberBeacon", (1.0, 0.62, 0.05), roughness=0.15, emissive=(3.2, 1.6, 0.05)))
    parts.append(_mat("Headlight", (1.0, 0.98, 0.92), roughness=0.10, emissive=(3.4, 3.2, 2.8)))
    parts.append(_mat("Taillight", (0.95, 0.08, 0.05), roughness=0.15, emissive=(2.8, 0.16, 0.08)))
    parts.append(_mat("DangerSign", (0.92, 0.75, 0.08), roughness=0.35, albedo_tex="danger_22kv.png"))
    parts.append(_mat("HazardStripe", (0.88, 0.68, 0.08), roughness=0.38, albedo_tex="hazard_stripe.png"))
    parts.append(_mat("MADZone", (0.0, 0.82, 0.96), metallic=0.0, roughness=0.40, emissive=(0.0, 0.55, 0.78)))
    for ph in PHASE_NAMES:
        parts.append(_mat(f"Phase{ph}", PHASE_COLORS_RGB[ph], metallic=0.85, roughness=0.22))
    parts.append("    }\n\n    def Xform \"Geometry\"\n    {")

    # 1. 12 m spun concrete pole body (10.2 m above ground) + steel top cap + collar bands + climbing pins + danger signs
    parts.append(_revolve_mesh(
        "PoleBody", [(POLE_R_BASE_M, 0.0), (POLE_R_TOP_M, POLE_HEIGHT_M)],
        24, (0.0, 0.0, 0.0), "/Pole22kV/Looks/Concrete", uv_u=2.0, uv_v=9.0, collider=True,
    ))
    parts.append(_cyl("PoleTopCap", (0.0, 0.0, POLE_HEIGHT_M + 0.012), POLE_R_TOP_M + 0.012, 0.024, "Z", "/Pole22kV/Looks/GalvSteel", collider=False))
    for k, zb in enumerate((MAIN_XARM_Z, FCO_XARM_Z, MAIN_XARM_Z - 0.65, FCO_XARM_Z - 0.55)):
        rb = _pole_r_at_z(zb)
        parts.append(_cyl(f"PoleCollar_{k}", (0.0, 0.0, zb), rb + 0.008, 0.055, "Z", "/Pole22kV/Looks/GalvSteel", collider=False))
        parts.append(_box_mesh(f"PoleCollarLug_{k}", (rb + 0.018, 0.0, zb), (0.032, 0.045, 0.050), "/Pole22kV/Looks/GalvSteel", tile_m=0.3, collider=False))
    for k, zs in enumerate(np.arange(3.0, 7.6, 0.45)):
        side = 1.0 if k % 2 == 0 else -1.0
        rs = _pole_r_at_z(float(zs))
        parts.append(_cyl(f"ClimbStep_{k}", (0.0, side * (rs + 0.06), float(zs)), 0.008, 0.13, "Y", "/Pole22kV/Looks/DarkSteel", collider=False))
    r_sign = _pole_r_at_z(8.66)
    parts.append(_box_mesh("DangerSign_Front", (r_sign + 0.010, 0.0, 8.66), (0.010, 0.20, 0.20), "/Pole22kV/Looks/DangerSign", collider=False, uv_stretch=True))
    parts.append(_box_mesh("DangerSign_Side", (0.0, r_sign + 0.010, 8.66), (0.010, 0.20, 0.20), "/Pole22kV/Looks/DangerSign", rot_xyz=(0.0, 0.0, 90.0), collider=False, uv_stretch=True))

    # 2. Main crossarm (textured L-angle profile) & diagonal braces + bolt heads
    parts.append(_box_mesh("MainCrossarm", (MAIN_XARM_X, 0.0, MAIN_XARM_Z), (MAIN_XARM_SECTION, MAIN_XARM_LEN_Y, MAIN_XARM_SECTION), "/Pole22kV/Looks/GalvSteel", tile_m=0.45, collider=True))
    parts.append(_box_mesh("MainCrossarmLip", (MAIN_XARM_X + 0.032, 0.0, MAIN_XARM_Z + 0.030), (0.014, MAIN_XARM_LEN_Y, 0.016), "/Pole22kV/Looks/DarkSteel", tile_m=0.4, collider=False))
    parts.append(_seg_cyl("MainBraceL", (0.10, -0.05, MAIN_XARM_Z - 0.65), (MAIN_XARM_X, -0.75, MAIN_XARM_Z - 0.02), 0.015, "/Pole22kV/Looks/GalvSteel"))
    parts.append(_seg_cyl("MainBraceR", (0.10, 0.05, MAIN_XARM_Z - 0.65), (MAIN_XARM_X, 0.75, MAIN_XARM_Z - 0.02), 0.015, "/Pole22kV/Looks/GalvSteel"))
    for k, yb in enumerate((-1.10, -0.75, -0.04, 0.04, 0.75, 1.10)):
        parts.append(_cyl(f"MainBolt_{k}", (MAIN_XARM_X + 0.042, yb, MAIN_XARM_Z), 0.011, 0.018, "X", "/Pole22kV/Looks/DarkSteel", collider=False))

    # 3. 3 x lathed 24 kV porcelain pin insulators + 3 ACSR-120/19 conductors (flat in |x|<=1.8, sagged outward)
    pin_prof = _pin_insulator_profile(INSULATOR_HEIGHT_M, INSULATOR_RADIUS_M)
    xs_local = np.concatenate([
        np.linspace(-CONDUCTOR_SPAN_HALF_X, -WORK_FLAT_HALF_X, 12, endpoint=False),
        np.linspace(-WORK_FLAT_HALF_X, WORK_FLAT_HALF_X, 9, endpoint=False),
        np.linspace(WORK_FLAT_HALF_X, CONDUCTOR_SPAN_HALF_X, 13),
    ])
    for ph in PHASE_NAMES:
        bx, by, bz = INSULATOR_BASES[ph]
        parts.append(_cyl(f"InsulatorPin_{ph}", (bx, by, bz - 0.025), 0.016, 0.075, "Z", "/Pole22kV/Looks/GalvSteel", collider=False))
        parts.append(_revolve_mesh(
            f"InsulatorBody_{ph}", pin_prof, 18, (bx, by, bz),
            "/Pole22kV/Looks/Porcelain", uv_u=2.0, uv_v=2.0, collider=True,
        ))
        cy, cz = CONDUCTOR_YZ[ph]
        parts.append(_cyl(f"InsulatorTie_{ph}", (bx, cy, cz), CONDUCTOR_RADIUS_M + 0.008, 0.065, "X", "/Pole22kV/Looks/GalvSteel", collider=False))
        pts_wire = [(float(x), cy, _conductor_z(float(x), cz)) for x in xs_local]
        parts.append(_tube_along_points(f"Conductor_{ph}", pts_wire, CONDUCTOR_RADIUS_M, f"/Pole22kV/Looks/Phase{ph}", n_seg=8))

    # 4. FCO crossarm + lathed 7-shed polymer insulators + brass latch hoods + curved catenary jumpers
    parts.append(_box_mesh("FCOCrossarm", (FCO_XARM_X, 0.0, FCO_XARM_Z), (FCO_XARM_SECTION, FCO_XARM_LEN_Y, FCO_XARM_SECTION), "/Pole22kV/Looks/GalvSteel", tile_m=0.45, collider=True))
    parts.append(_seg_cyl("FCOBraceL", (0.11, -0.05, FCO_XARM_Z - 0.55), (FCO_XARM_X, -0.65, FCO_XARM_Z - 0.02), 0.013, "/Pole22kV/Looks/GalvSteel"))
    parts.append(_seg_cyl("FCOBraceR", (0.11, 0.05, FCO_XARM_Z - 0.55), (FCO_XARM_X, 0.65, FCO_XARM_Z - 0.02), 0.013, "/Pole22kV/Looks/GalvSteel"))
    fco_prof = _fco_insulator_profile(0.32)
    for ph in PHASE_NAMES:
        fy = FCO_PHASE_Y[ph]
        parts.append(_box_mesh(f"FCOBracket_{ph}", (0.28, fy, FCO_XARM_Z), (0.25, 0.042, 0.042), "/Pole22kV/Looks/GalvSteel", tile_m=0.35, collider=True))
        parts.append(_revolve_mesh(
            f"FCOInsulator_{ph}", fco_prof, 14, (0.40, fy, FCO_XARM_Z + 0.08),
            "/Pole22kV/Looks/PolymerGrey", rot_xyz=(0.0, 15.0, 0.0), uv_u=1.5, uv_v=2.0, collider=True,
        ))
        ring_top = fco_ring_pos(ph, FCO_ANGLE_CLOSED_RAD)
        if _has_cad("fco_hood_hardware.usdc"):
            parts.append(_cad_instance(f"FCOTopHood_{ph}", "../cad/fco_hood_hardware.usdc", pos=ring_top, instanceable=True))
        else:
            parts.append(_box_mesh(f"FCOTopHood_{ph}", (ring_top[0] - 0.025, fy, ring_top[2] + 0.008), (0.085, 0.046, 0.042), "/Pole22kV/Looks/Brass", tile_m=0.25, collider=True))
        parts.append(_box_mesh(f"FCOBottomHinge_{ph}", (FCO_HINGE_X - 0.02, fy, FCO_HINGE_Z), (0.068, 0.046, 0.038), "/Pole22kV/Looks/GalvSteel", tile_m=0.25, collider=True))
        parts.append(_cyl(f"FCOHingePin_{ph}", (FCO_HINGE_X, fy, FCO_HINGE_Z), 0.009, 0.056, "Y", "/Pole22kV/Looks/Brass", collider=False))
        # Curved jumper wire from main conductor to FCO top terminal
        cy, cz = CONDUCTOR_YZ[ph]
        p0 = np.array([MAIN_XARM_X + 0.16, cy, cz])
        p2 = np.array([ring_top[0] - 0.02, fy, ring_top[2] + 0.02])
        p1 = 0.5 * (p0 + p2) + np.array([0.08, 0.0, -0.14])
        j_pts = [tuple(((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2).tolist()) for t in np.linspace(0.0, 1.0, 12)]
        parts.append(_tube_along_points(f"FCOJumper_{ph}", j_pts, 0.0058, f"/Pole22kV/Looks/Phase{ph}", n_seg=7))
        parts.append(_cyl(f"FCOJumperTap_{ph}", tuple(p0.tolist()), 0.015, 0.028, "Z", "/Pole22kV/Looks/Brass", collider=False))
        if ph != "C":
            parts.append(_seg_cyl(f"FCOTubeStatic_{ph}", (FCO_HINGE_X, fy, FCO_HINGE_Z), ring_top, FCO_TUBE_RADIUS_M, "/Pole22kV/Looks/FRPBoom"))
            parts.append(_torus_ring_mesh(f"FCORingStatic_{ph}", (ring_top[0] + 0.02, fy, ring_top[2]), 0.022, 0.004, "Y", "/Pole22kV/Looks/Brass", n_major=18, n_minor=5))

    # 5. Wireframe MAD electrical safety zone rings around Phase C and Phase C FCO top (QCVN 25:2025/BCT, no collider)
    cy_c, cz_c = CONDUCTOR_YZ["C"]
    mad_mat = "/Pole22kV/Looks/MADZone"
    for k, rx_ring in enumerate((0.30, 0.90, 1.50, 2.10)):
        parts.append(_torus_ring_mesh(f"MADZone_PhaseC_Ring{k}", (rx_ring, cy_c, cz_c), MAD_QCVN_22KV_M, 0.0042, "X", mad_mat))
    for k, ang_deg in enumerate((0.0, 90.0, 180.0, 270.0)):
        ang = math.radians(ang_deg)
        ry_rail = cy_c + MAD_QCVN_22KV_M * math.cos(ang)
        rz_rail = cz_c + MAD_QCVN_22KV_M * math.sin(ang)
        parts.append(_cyl(f"MADZone_PhaseC_Rail{k}", (1.20, ry_rail, rz_rail), 0.0032, 1.80, "X", mad_mat, collider=False))
    fco_c_top = fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD)
    for ax_name in ("X", "Y", "Z"):
        parts.append(_torus_ring_mesh(f"MADZone_FCOTopC_Ring{ax_name}", fco_c_top, MAD_QCVN_22KV_M, 0.0042, ax_name, mad_mat))

    # 6. Detailed lowered FRP insulated bucket + pedestal + telescoping boom + utility truck
    bx, by = BUCKET_CENTER_XY
    sx, sy, sz = BUCKET_SIZE_XYZ
    if _has_cad("frp_bucket_pedestal.usdc"):
        parts.append(_cad_instance("FRPBucketAndPedestal", "../cad/frp_bucket_pedestal.usdc", instanceable=True))
    else:
        parts.append(_box_mesh("BucketFloor", (bx, by, BUCKET_FLOOR_Z), (sx, sy, 0.09), "/Pole22kV/Looks/FRPBucket", tile_m=0.6, collider=False))
        parts.append(_box_mesh("BucketMat", (bx, by, BUCKET_FLOOR_Z + 0.052), (sx - 0.12, sy - 0.12, 0.015), "/Pole22kV/Looks/RubberTire", tile_m=0.4, collider=False))
        parts.append(_box_mesh("BucketWallN", (bx + 0.5 * sx, by, BUCKET_FLOOR_Z + 0.5 * sz), (0.055, sy, sz), "/Pole22kV/Looks/FRPBucket", tile_m=0.6, collider=False))
        parts.append(_box_mesh("BucketWallE", (bx, by + 0.5 * sy, BUCKET_FLOOR_Z + 0.5 * sz), (sx, 0.055, sz), "/Pole22kV/Looks/FRPBucket", tile_m=0.6, collider=False))
        parts.append(_box_mesh("BucketWallW", (bx, by - 0.5 * sy, BUCKET_FLOOR_Z + 0.5 * sz), (sx, 0.055, sz), "/Pole22kV/Looks/FRPBucket", tile_m=0.6, collider=False))
        parts.append(_box_mesh("BucketWallS", (bx - 0.5 * sx, by, BUCKET_FLOOR_Z + 0.5 * sz), (0.055, sy, sz), "/Pole22kV/Looks/FRPBucket", tile_m=0.6, collider=False))
        # Molded bucket top rim & hazard stripe bands
        rim_z = BUCKET_FLOOR_Z + sz + 0.02
        parts.append(_box_mesh("BucketRimN", (bx + 0.5 * sx, by, rim_z), (0.095, sy + 0.08, 0.045), "/Pole22kV/Looks/FRPBucket", tile_m=0.5, collider=False))
        parts.append(_box_mesh("BucketRimS", (bx - 0.5 * sx, by, rim_z), (0.095, sy + 0.08, 0.045), "/Pole22kV/Looks/FRPBucket", tile_m=0.5, collider=False))
        parts.append(_box_mesh("BucketRimE", (bx, by + 0.5 * sy, rim_z), (sx + 0.08, 0.095, 0.045), "/Pole22kV/Looks/FRPBucket", tile_m=0.5, collider=False))
        parts.append(_box_mesh("BucketRimW", (bx, by - 0.5 * sy, rim_z), (sx + 0.08, 0.095, 0.045), "/Pole22kV/Looks/FRPBucket", tile_m=0.5, collider=False))
        # Upper hazard stripe bands just below the molded top rim (clearly visible in Overview/Close-Up/Ground-Up)
        hz_z = BUCKET_FLOOR_Z + sz - 0.11
        parts.append(_box_mesh("BucketHazardN", (bx + 0.5 * sx + 0.032, by, hz_z), (0.008, sy - 0.06, 0.085), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))
        parts.append(_box_mesh("BucketHazardS", (bx - 0.5 * sx - 0.032, by, hz_z), (0.008, sy - 0.06, 0.085), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))
        parts.append(_box_mesh("BucketHazardE", (bx, by + 0.5 * sy + 0.032, hz_z), (sx - 0.06, 0.008, 0.085), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))
        parts.append(_box_mesh("BucketHazardW", (bx, by - 0.5 * sy - 0.032, hz_z), (sx - 0.06, 0.008, 0.085), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))

        # UR10e riser pedestal + base plate + flange + gussets + bolts
        rx, ry, rz = ROBOT_BASE_POS
        ped_h = rz - BUCKET_FLOOR_Z
        parts.append(_revolve_mesh("RobotPedestal", [(0.100, 0.0), (0.092, ped_h - 0.03)], 20, (rx, ry, BUCKET_FLOOR_Z), "/Pole22kV/Looks/GalvSteel", uv_u=1.5, uv_v=2.0, collider=False))
        parts.append(_cyl("RobotPedestalBase", (rx, ry, BUCKET_FLOOR_Z + 0.06), 0.155, 0.025, "Z", "/Pole22kV/Looks/DarkSteel", collider=False))
        parts.append(_cyl("RobotPedestalFlange", (rx, ry, rz - 0.016), 0.132, 0.032, "Z", "/Pole22kV/Looks/DarkSteel", collider=False))
        for k in range(6):
            a = 2.0 * math.pi * k / 6.0
            parts.append(_cyl(f"PedBolt_{k}", (rx + 0.108 * math.cos(a), ry + 0.108 * math.sin(a), rz - 0.036), 0.008, 0.014, "Z", "/Pole22kV/Looks/GalvSteel", collider=False))

    if _has_cad("bucket_truck.usdc"):
        parts.append(_cad_instance("BucketTruck", "../cad/bucket_truck.usdc", instanceable=True))
    else:
        # Telescoping boom (lower steel + upper fiberglass orange) + hydraulic ram + leveling mount
        p_turret = (bx + 2.35, by + 0.85, 1.85)
        p_mid_boom = (bx + 1.35, by + 0.45, 4.70)
        p_bucket_mt = (bx + 0.35, by + 0.0, BUCKET_FLOOR_Z - 0.05)
        parts.append(_seg_cyl("LowerBoomSteel", p_turret, p_mid_boom, 0.145, "/Pole22kV/Looks/TruckWhite", collider=False))
        parts.append(_seg_cyl("UpperBoomFRP", p_mid_boom, p_bucket_mt, 0.105, "/Pole22kV/Looks/FRPBoom", collider=False))
        parts.append(_seg_cyl("BoomCylinder", (bx + 2.10, by + 0.78, 1.35), (bx + 1.50, by + 0.50, 3.85), 0.052, "/Pole22kV/Looks/DarkSteel", collider=False))
        parts.append(_box_mesh("BucketLevelMount", (bx + 0.38, by, BUCKET_FLOOR_Z - 0.10), (0.34, 0.28, 0.22), "/Pole22kV/Looks/DarkSteel", tile_m=0.4, collider=False))
        parts.append(_cyl("BoomTurret", p_turret, 0.38, 0.65, "Z", "/Pole22kV/Looks/DarkSteel", collider=False))

        # Detailed utility bucket truck parked on the asphalt lane (y ~ 2.6 m)
        tx, ty = bx + 2.95, by + 0.85
        parts.append(_box_mesh("TruckBed", (tx - 0.35, ty, 0.98), (3.90, 2.24, 0.92), "/Pole22kV/Looks/TruckWhite", tile_m=1.2, collider=False))
        parts.append(_box_mesh("TruckStripe", (tx - 0.35, ty, 0.62), (3.94, 2.28, 0.22), "/Pole22kV/Looks/TruckBlue", tile_m=1.0, collider=False))
        parts.append(_box_mesh("TruckCab", (tx + 2.35, ty, 1.48), (1.75, 2.14, 1.88), "/Pole22kV/Looks/TruckWhite", tile_m=1.2, collider=False))
        parts.append(_box_mesh("TruckWindshield", (tx + 3.22, ty, 1.78), (0.06, 1.88, 0.78), "/Pole22kV/Looks/CabGlass", collider=False))
        parts.append(_box_mesh("TruckSideGlass", (tx + 2.48, ty, 1.80), (1.10, 2.18, 0.68), "/Pole22kV/Looks/CabGlass", collider=False))
        parts.append(_box_mesh("TruckGrille", (tx + 3.24, ty, 1.02), (0.05, 1.56, 0.42), "/Pole22kV/Looks/DarkSteel", collider=False))
        parts.append(_box_mesh("TruckBumperFront", (tx + 3.30, ty, 0.58), (0.14, 2.20, 0.18), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))
        parts.append(_box_mesh("TruckBumperRear", (tx - 2.32, ty, 0.56), (0.14, 2.24, 0.18), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))
        parts.append(_cyl("TruckBeacon", (tx + 2.35, ty, 2.50), 0.11, 0.16, "Z", "/Pole22kV/Looks/AmberBeacon", collider=False))
        for k, side in enumerate((-1.0, 1.0)):
            parts.append(_box_mesh(f"TruckHeadlight_{k}", (tx + 3.25, ty + side * 0.88, 0.96), (0.04, 0.24, 0.14), "/Pole22kV/Looks/Headlight", collider=False))
            parts.append(_box_mesh(f"TruckTaillight_{k}", (tx - 2.32, ty + side * 0.88, 0.88), (0.04, 0.26, 0.12), "/Pole22kV/Looks/Taillight", collider=False))
            parts.append(_box_mesh(f"TruckMirror_{k}", (tx + 2.95, ty + side * 1.18, 1.82), (0.10, 0.14, 0.30), "/Pole22kV/Looks/DarkSteel", collider=False))
            for j, lx in enumerate((tx - 1.55, tx - 0.55, tx + 0.45, tx + 1.15)):
                parts.append(_box_mesh(f"LockerSeam_{k}_{j}", (lx, ty + side * 1.13, 1.06), (0.025, 0.012, 0.62), "/Pole22kV/Looks/DarkSteel", collider=False))
                parts.append(_box_mesh(f"LockerHandle_{k}_{j}", (lx + 0.22, ty + side * 1.14, 1.24), (0.12, 0.02, 0.035), "/Pole22kV/Looks/GalvSteel", collider=False))
        for k, (wx, wy) in enumerate(((tx - 1.35, ty - 1.08), (tx - 1.35, ty + 1.08), (tx + 2.25, ty - 1.08), (tx + 2.25, ty + 1.08))):
            parts.append(_cyl(f"TruckWheel_{k}", (wx, wy, 0.46), 0.44, 0.30, "Y", "/Pole22kV/Looks/RubberTire", collider=False))
            parts.append(_cyl(f"TruckHub_{k}", (wx, wy, 0.46), 0.24, 0.32, "Y", "/Pole22kV/Looks/GalvSteel", collider=False))
        for k, side in enumerate((-1.0, 1.0)):
            parts.append(_box_mesh(f"OutriggerBeam_{k}", (tx - 0.55, ty + side * 1.45, 0.58), (0.18, 0.95, 0.18), "/Pole22kV/Looks/HazardStripe", collider=False, uv_stretch=True))
            parts.append(_cyl(f"OutriggerLeg_{k}", (tx - 0.55, ty + side * 1.85, 0.31), 0.065, 0.56, "Z", "/Pole22kV/Looks/DarkSteel", collider=False))
            parts.append(_box_mesh(f"OutriggerPad_{k}", (tx - 0.55, ty + side * 1.85, 0.048), (0.44, 0.44, 0.04), "/Pole22kV/Looks/FRPBoom", collider=False))

    parts.append("    }\n}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def write_clamp_usd(path: str) -> None:
    """22 kV hotline tap clamp with C-jaw saddle, eye-bolt torus ring, and curved tap lead."""
    if _has_cad("hotline_clamp.usdc"):
        content = USD_HEADER.format(default_prim="HotlineClamp") + f"""
def Xform "HotlineClamp" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = true
    float physics:mass = {CLAMP_MASS_KG:.3f}
    float3 physics:diagonalInertia = (0.002, 0.002, 0.002)
    def Xform "CAD" (
        prepend references = @../cad/hotline_clamp.usdc@
    ) {{}}
}}
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return
    lead_pts = [(0.0, 0.015, -0.025), (-0.06, 0.025, -0.065), (-0.13, 0.030, -0.145), (-0.18, 0.025, -0.260)]
    eye_ring = _torus_ring_mesh("EyeRing", (0.0, 0.0, -0.128), 0.018, 0.0045, "X", "/HotlineClamp/Looks/Silver", n_major=18, n_minor=5)
    lead_tube = _tube_along_points("TapStub", lead_pts, 0.0068, "/HotlineClamp/Looks/TapLead", n_seg=7)
    content = USD_HEADER.format(default_prim="HotlineClamp") + f"""
def Xform "HotlineClamp" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = true
    float physics:mass = {CLAMP_MASS_KG:.3f}
    float3 physics:diagonalInertia = (0.002, 0.002, 0.002)
    def Scope "Looks"
    {{{_mat("Bronze", (0.86, 0.62, 0.20), metallic=0.90, roughness=0.22)}{_mat("Silver", (0.84, 0.86, 0.88), metallic=0.92, roughness=0.18)}{_mat("TapLead", (0.10, 0.10, 0.12), metallic=0.05, roughness=0.62)}
    }}
    def Cube "JawBody" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        double size = 1.0
        double3 xformOp:translate = (0.0, 0.0, 0.006)
        float3 xformOp:scale = (0.058, 0.062, 0.068)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </HotlineClamp/Looks/Bronze>
    }}
    def Cylinder "UpperHook" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "X"
        double radius = 0.022
        double height = 0.060
        double3 xformOp:translate = (0.0, 0.0, 0.028)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </HotlineClamp/Looks/Bronze>
    }}
    def Cylinder "SpringCollar" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = 0.018
        double height = 0.026
        double3 xformOp:translate = (0.0, 0.0, -0.038)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </HotlineClamp/Looks/Silver>
    }}
    def Cylinder "EyeBolt" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = 0.0085
        double height = 0.088
        double3 xformOp:translate = (0.0, 0.0, -0.072)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </HotlineClamp/Looks/Silver>
    }}{eye_ring}{lead_tube}
}}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_fco_tube_usd(path: str) -> None:
    """Phase C FCO fuse tube as a kinematic RigidBody with origin (0,0,0) at the bottom hinge."""
    if _has_cad("fco_fuse_tube_c.usdc"):
        content = USD_HEADER.format(default_prim="FCOPhaseC") + f"""
def Xform "FCOPhaseC" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = true
    float physics:mass = {FCO_TUBE_MASS_KG:.3f}
    float3 physics:diagonalInertia = (0.015, 0.015, 0.001)
    def Xform "CAD" (
        prepend references = @../cad/fco_fuse_tube_c.usdc@
    ) {{}}
}}
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return
    pull_ring = _torus_ring_mesh("PullRing", (0.020, 0.0, FCO_TUBE_LEN_M), 0.024, 0.0045, "Y", "/FCOPhaseC/Looks/Brass", n_major=20, n_minor=5)
    content = USD_HEADER.format(default_prim="FCOPhaseC") + f"""
def Xform "FCOPhaseC" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = true
    float physics:mass = {FCO_TUBE_MASS_KG:.3f}
    float3 physics:diagonalInertia = (0.015, 0.015, 0.001)
    def Scope "Looks"
    {{{_mat("FuseTube", (0.86, 0.24, 0.09), metallic=0.04, roughness=0.30, clearcoat=0.35)}{_mat("Brass", (0.88, 0.72, 0.22), metallic=0.90, roughness=0.20)}
    }}
    def Cylinder "Tube" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {FCO_TUBE_RADIUS_M:.4f}
        double height = {FCO_TUBE_LEN_M:.4f}
        double3 xformOp:translate = (0.0, 0.0, {0.5 * FCO_TUBE_LEN_M:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FCOPhaseC/Looks/FuseTube>
    }}
    def Cylinder "BottomFerrule" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {FCO_TUBE_RADIUS_M + 0.005:.4f}
        double height = 0.048
        double3 xformOp:translate = (0.0, 0.0, 0.024)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FCOPhaseC/Looks/Brass>
    }}
    def Cylinder "TopFerrule" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {FCO_TUBE_RADIUS_M + 0.006:.4f}
        double height = 0.056
        double3 xformOp:translate = (0.0, 0.0, {FCO_TUBE_LEN_M - 0.016:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FCOPhaseC/Looks/Brass>
    }}{pull_ring}
}}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_hotstick_usd(path: str) -> None:
    """IEC 60855-1 FRP insulated hotstick (kinematic RigidBody attached to wrist_3_link, +Z axis)."""
    mark_z = max(0.08, TOOL_LENGTH_M - MAD_QCVN_22KV_M)
    shaft = _revolve_mesh("Shaft", [(TOOL_RADIUS_M, 0.0), (TOOL_RADIUS_M * 0.94, TOOL_LENGTH_M)],
                          18, (0.0, 0.0, 0.0), "/FRPHotStick/Looks/FRPYellow", uv_u=1.0, uv_v=4.0, collider=False)
    content = USD_HEADER.format(default_prim="FRPHotStick") + f"""
def Xform "FRPHotStick" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = true
    float physics:mass = {TOOL_MASS_KG:.3f}
    float3 physics:diagonalInertia = (0.095, 0.095, 0.002)
    def Scope "Looks"
    {{{_mat("FRPYellow", (0.94, 0.66, 0.03), metallic=0.0, roughness=0.24, clearcoat=0.55, clearcoat_roughness=0.08,
            albedo_tex="frp_yellow_albedo.png", rough_tex="frp_yellow_roughness.png")}{_mat("RubberGrip", (0.11, 0.11, 0.13), metallic=0.0, roughness=0.80)}{_mat("CautionRed", (0.90, 0.10, 0.08), metallic=0.0, roughness=0.28)}{_mat("SteelHead", (0.80, 0.82, 0.85), metallic=0.92, roughness=0.18)}
    }}
    def Cylinder "AdapterCollar" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {TOOL_RADIUS_M + 0.015:.4f}
        double height = 0.075
        double3 xformOp:translate = (0.0, 0.0, 0.0375)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FRPHotStick/Looks/RubberGrip>
    }}{shaft}
    def Cylinder "MADGuardRing" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {TOOL_RADIUS_M + 0.019:.4f}
        double height = 0.026
        double3 xformOp:translate = (0.0, 0.0, {mark_z:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FRPHotStick/Looks/CautionRed>
    }}
    def Cylinder "TipFerrule" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {TOOL_RADIUS_M + 0.005:.4f}
        double height = 0.048
        double3 xformOp:translate = (0.0, 0.0, {TOOL_LENGTH_M - 0.024:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FRPHotStick/Looks/SteelHead>
    }}
    def Cube "UniversalHead" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        double size = 1.0
        double3 xformOp:translate = (0.0, 0.0, {TOOL_LENGTH_M + 0.010:.4f})
        float3 xformOp:scale = (0.042, 0.032, 0.056)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </FRPHotStick/Looks/SteelHead>
    }}
    def Cylinder "DisconnectProng" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "X"
        double radius = 0.0055
        double height = 0.062
        double3 xformOp:translate = (0.026, 0.0, {TOOL_LENGTH_M + 0.018:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </FRPHotStick/Looks/SteelHead>
    }}
}}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_arc_flash_usd(path: str) -> None:
    """Multi-part electrical arc flash: plasma core, 9 jagged tendrils, 4 sparks, halo, and SphereLight."""
    rng = np.random.default_rng(77)
    tendrils: List[str] = []
    for k in range(9):
        d = rng.normal(size=3)
        d /= max(float(np.linalg.norm(d)), 1e-6)
        length = float(rng.uniform(0.13, 0.24))
        pts = [(0.0, 0.0, 0.0)]
        for s in (0.25, 0.52, 0.78, 1.0):
            jitter = rng.normal(scale=0.036 * (1.0 - 0.25 * s), size=3) if s < 1.0 else np.zeros(3)
            pts.append(tuple((d * length * s + jitter).tolist()))
        tendrils.append(_tube_along_points(f"ArcTendril_{k}", pts, 0.0042, "/ArcFlash/Looks/ArcTendril", n_seg=5))
    for k in range(4):
        d = rng.normal(size=3)
        d /= max(float(np.linalg.norm(d)), 1e-6)
        r0 = float(rng.uniform(0.09, 0.14))
        r1 = r0 + float(rng.uniform(0.045, 0.085))
        tendrils.append(_seg_cyl(f"ArcSpark_{k}", tuple((d * r0).tolist()), tuple((d * r1).tolist()), 0.0022, "/ArcFlash/Looks/ArcSpark", collider=False))
    tendril_str = "".join(tendrils)
    content = USD_HEADER.format(default_prim="ArcFlash") + f"""
def Xform "ArcFlash" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:kinematicEnabled = true
    float physics:mass = 0.001
    float3 physics:diagonalInertia = (0.0001, 0.0001, 0.0001)
    def Scope "Looks"
    {{{_mat("ArcCore", (0.95, 0.99, 1.0), opacity=1.0, emissive=(24.0, 34.0, 56.0))}{_mat("ArcTendril", (0.80, 0.95, 1.0), opacity=1.0, emissive=(18.0, 28.0, 52.0))}{_mat("ArcSpark", (1.0, 0.72, 0.18), opacity=1.0, emissive=(22.0, 10.0, 1.5))}{_mat("ArcHalo", (1.0, 0.62, 0.14), roughness=0.95, opacity=0.13, ior=1.0, emissive=(3.2, 1.2, 0.15))}
    }}
    def SphereLight "ArcLight"
    {{
        float inputs:intensity = 85000.0
        float inputs:radius = 0.050
        color3f inputs:color = (0.68, 0.88, 1.0)
    }}
    def Sphere "Core" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        double radius = 0.020
        rel material:binding = </ArcFlash/Looks/ArcCore>
    }}
    def Sphere "Halo" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        double radius = 0.068
        rel material:binding = </ArcFlash/Looks/ArcHalo>
    }}{tendril_str}
}}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _merged_quad_mesh(
    name: str,
    pts: Sequence[Tuple[float, float, float]],
    idx: Sequence[int],
    uvs: Sequence[Tuple[float, float]],
    mat_path: str,
    double_sided: bool = True,
) -> str:
    arr = np.asarray(pts, dtype=np.float64)
    pmin, pmax = arr.min(axis=0), arr.max(axis=0)
    n_quads = len(idx) // 4
    ds = "\n            uniform bool doubleSided = true" if double_sided else ""
    pts_str = ", ".join(f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})" for p in pts)
    uv_str = ", ".join(f"({u:.2f}, {v:.2f})" for u, v in uvs)
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{{ds}
            float3[] extent = [({pmin[0]:.3f}, {pmin[1]:.3f}, {pmin[2]:.3f}), ({pmax[0]:.3f}, {pmax[1]:.3f}, {pmax[2]:.3f})]
            rel material:binding = <{mat_path}>
            int[] faceVertexCounts = [{", ".join(["4"] * n_quads)}]
            int[] faceVertexIndices = [{", ".join(map(str, idx))}]
            point3f[] points = [{pts_str}]
            texCoord2f[] primvars:st = [{uv_str}] (
                interpolation = "faceVarying"
            )
        }}"""


def _build_realistic_trees_and_shrubs(include_trees: bool = True) -> List[str]:
    """Build merged branching bark trunks + alpha-cutout crossed leaf-cluster cards (no sphere trees)."""
    rng = np.random.default_rng(31415)
    t_pts: List[Tuple[float, float, float]] = []
    t_idx: List[int] = []
    t_uvs: List[Tuple[float, float]] = []

    fol_pts: Dict[str, List[Tuple[float, float, float]]] = {"a": [], "b": [], "c": []}
    fol_idx: Dict[str, List[int]] = {"a": [], "b": [], "c": []}
    fol_uvs: Dict[str, List[Tuple[float, float]]] = {"a": [], "b": [], "c": []}

    def _add_taper_seg(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, n_seg: int = 6) -> None:
        d = p1 - p0
        h = max(float(np.linalg.norm(d)), 1e-5)
        w = d / h
        ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(w, ref)
        u /= max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(w, u)
        base = len(t_pts)
        for i in range(n_seg):
            a = 2.0 * math.pi * i / n_seg
            rad = math.cos(a) * u + math.sin(a) * v
            t_pts.append(tuple((p0 + r0 * rad).tolist()))
        for i in range(n_seg):
            a = 2.0 * math.pi * i / n_seg
            rad = math.cos(a) * u + math.sin(a) * v
            t_pts.append(tuple((p1 + r1 * rad).tolist()))
        v_rep = max(1.0, h * 0.85)
        for i in range(n_seg):
            j = (i + 1) % n_seg
            t_idx.extend([base + i, base + j, base + n_seg + j, base + n_seg + i])
            u0, u1 = i / n_seg, (i + 1) / n_seg
            t_uvs.extend([(u0, 0.0), (u1, 0.0), (u1, v_rep), (u0, v_rep)])

    def _add_leaf_card(bucket: str, center: np.ndarray, width: float, height: float, yaw: float, tilt: float) -> None:
        cy, sy = math.cos(yaw), math.sin(yaw)
        ct, st = math.cos(tilt), math.sin(tilt)
        right = np.array([cy, sy, 0.0])
        fwd = np.array([-sy, cy, 0.0])
        up = st * fwd + ct * np.array([0.0, 0.0, 1.0])
        hw, hh = 0.5 * width, 0.5 * height
        pts_l = fol_pts[bucket]
        base = len(pts_l)
        pts_l.extend([
            tuple((center - hw * right - hh * up).tolist()),
            tuple((center + hw * right - hh * up).tolist()),
            tuple((center + hw * right + hh * up).tolist()),
            tuple((center - hw * right + hh * up).tolist()),
        ])
        fol_idx[bucket].extend([base, base + 1, base + 2, base + 3])
        fol_uvs[bucket].extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    def _add_cluster(bucket: str, center: np.ndarray, scale: float, n_cards: int = 3) -> None:
        yaw0 = float(rng.uniform(0.0, math.pi))
        for k in range(n_cards):
            yaw = yaw0 + k * (math.pi / n_cards) + float(rng.uniform(-0.22, 0.22))
            tilt = float(rng.uniform(-0.55, 0.55))
            off = rng.normal(scale=0.18 * scale, size=3)
            _add_leaf_card(bucket, center + off, scale * float(rng.uniform(0.92, 1.18)), scale * float(rng.uniform(0.90, 1.15)), yaw, tilt)

    keys = ("a", "b", "c")
    tree_idx = 0
    if include_trees:
        for side_y in (-20.0, -34.0, 21.0, 35.0):
            for xt in range(-66, 70, 14):
                tx = float(xt) + float(rng.uniform(-4.0, 4.0))
                ty = side_y + float(rng.uniform(-3.8, 3.8))
                # Keep GroundUpCam (-5.2, 14.5) sightline to pole/truck completely unobstructed
                if ty > 10.0 and -12.0 < tx < 2.0 and ty < 22.0:
                    continue
                th = float(rng.uniform(4.8, 8.6))
                r_base = float(rng.uniform(0.18, 0.30))
                lean = np.array([float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.35, 0.35)), 0.0])
                p_base = np.array([tx, ty, 0.0])
                p_mid = np.array([tx, ty, 0.55 * th]) + 0.5 * lean
                p_top = np.array([tx, ty, th]) + lean
                _add_taper_seg(p_base, p_mid, r_base, r_base * 0.68, n_seg=6)
                _add_taper_seg(p_mid, p_top, r_base * 0.68, r_base * 0.36, n_seg=5)

                main_k = keys[tree_idx % 3]
                alt_k = keys[(tree_idx + 1) % 3]
                _add_cluster(main_k, p_top + np.array([0.0, 0.0, 0.9]), scale=float(rng.uniform(2.6, 3.6)), n_cards=4)
                _add_cluster(alt_k, p_top + np.array([0.0, 0.0, 1.9]), scale=float(rng.uniform(2.0, 2.9)), n_cards=3)

                n_branches = int(rng.integers(5, 7))
                for b in range(n_branches):
                    az = 2.0 * math.pi * b / n_branches + float(rng.uniform(-0.35, 0.35))
                    elev = float(rng.uniform(0.42, 0.92))
                    blen = float(rng.uniform(1.8, 3.4))
                    start_f = float(rng.uniform(0.60, 0.94))
                    b0 = p_base + (p_top - p_base) * start_f
                    bdir = np.array([math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)])
                    b1 = b0 + blen * bdir
                    _add_taper_seg(b0, b1, r_base * 0.36, r_base * 0.12, n_seg=5)
                    ck = main_k if b % 2 == 0 else alt_k
                    _add_cluster(ck, b1, scale=float(rng.uniform(2.3, 3.4)), n_cards=3)
                    _add_cluster(main_k, 0.5 * (b0 + b1) + np.array([0.0, 0.0, 0.5]), scale=float(rng.uniform(1.8, 2.6)), n_cards=2)
                tree_idx += 1

    # Low leafy roadside shrubs along both verges (clear of road, pole, and GroundUpCam)
    for k in range(28):
        side = -1.0 if k % 2 == 0 else 1.0
        sx = float(rng.uniform(-62.0, 62.0))
        sy = side * float(rng.uniform(11.5, 16.5))
        if side < 0.0:
            sy = float(rng.uniform(-7.5, -3.5))
        if sy > 8.0 and -11.0 < sx < 2.0:
            continue
        sh = float(rng.uniform(1.1, 1.9))
        _add_cluster(keys[k % 3], np.array([sx, sy, 0.48 * sh]), scale=sh, n_cards=4)

    meshes: List[str] = []
    if t_pts:
        meshes.append(_merged_quad_mesh("TreeTrunks", t_pts, t_idx, t_uvs, "/OutdoorEnv/Looks/Bark", double_sided=False))
    for k in keys:
        if fol_pts[k]:
            meshes.append(_merged_quad_mesh(f"FoliageCards_{k.upper()}", fol_pts[k], fol_idx[k], fol_uvs[k], f"/OutdoorEnv/Looks/Leaf{k.upper()}", double_sided=True))
    return meshes


def _build_distant_hill_ring(radius: float = 340.0, n_seg: int = 120) -> str:
    """Subtle 360-deg rolling distant hill ridge so the horizon never looks like a razor-flat line."""
    pts: List[Tuple[float, float, float]] = []
    idx: List[int] = []
    uvs: List[Tuple[float, float]] = []
    for i in range(n_seg):
        a = 2.0 * math.pi * i / n_seg
        cx, cy = radius * math.cos(a), radius * math.sin(a)
        h = 16.0 + 9.0 * math.sin(3.0 * a + 0.4) + 6.0 * math.cos(7.0 * a - 1.1) + 3.5 * math.sin(13.0 * a)
        pts.append((cx, cy, -2.0))
        pts.append((cx, cy, max(6.0, h)))
    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Inward-facing + doubleSided
        idx.extend([2 * i, 2 * i + 1, 2 * j + 1, 2 * j])
        uvs.extend([(i / n_seg, 0.0), (i / n_seg, 1.0), ((i + 1) / n_seg, 1.0), ((i + 1) / n_seg, 0.0)])
    return _merged_quad_mesh("DistantHills", pts, idx, uvs, "/OutdoorEnv/Looks/DistantHill", double_sided=True)


def write_env_outdoor_usd(path: str, cc0_dir: str = ASSETS_CC0_DIR) -> None:
    """Camera-only outdoor utility corridor (zero colliders; keeps RL training scenes fast)."""
    cc0 = _load_cc0_manifest(cc0_dir)

    def _cc0_scaled(aid: str, target_h: float) -> Tuple[str, Tuple[float, float, float], float, float]:
        info = cc0[aid]
        sx, sy, sz = (float(v) for v in info["size_xyz"])
        s = target_h / max(sz, 1e-4)
        return f"../cc0_models/{info['aligned']}", (s, s, s), sx * s, sy * s

    parts: List[str] = [USD_HEADER.format(default_prim="OutdoorEnv")]
    parts.append('def Xform "OutdoorEnv"\n{\n    def Scope "Looks"\n    {')
    parts.append(_mat("Asphalt", (0.14, 0.15, 0.16), roughness=0.84,
                      albedo_tex="asphalt_albedo.png", rough_tex="asphalt_roughness.png", normal_tex="asphalt_normal.png"))
    parts.append(_mat("Grass", (0.19, 0.25, 0.13), roughness=0.92,
                      albedo_tex="grass_albedo.png", rough_tex="grass_roughness.png", normal_tex="grass_normal.png"))
    parts.append(_mat("Concrete", (0.52, 0.52, 0.49), roughness=0.86,
                      albedo_tex="concrete_albedo.png", rough_tex="concrete_roughness.png", normal_tex="concrete_normal.png"))
    parts.append(_mat("GalvSteel", (0.58, 0.61, 0.65), metallic=0.85, roughness=0.38,
                      albedo_tex="galv_steel_albedo.png", rough_tex="galv_steel_roughness.png"))
    parts.append(_mat("DarkSteel", (0.18, 0.20, 0.22), metallic=0.78, roughness=0.45))
    parts.append(_mat("Porcelain", (0.30, 0.11, 0.06), roughness=0.18, clearcoat=0.6))
    parts.append(_mat("RoadYellow", (0.86, 0.68, 0.12), roughness=0.72))
    parts.append(_mat("RoadWhite", (0.84, 0.85, 0.84), roughness=0.74))
    parts.append(_mat("Bark", (0.20, 0.16, 0.12), roughness=0.90,
                      albedo_tex="bark_albedo.png", rough_tex="bark_roughness.png", normal_tex="bark_normal.png"))
    parts.append(_mat("LeafA", (0.16, 0.30, 0.11), roughness=0.68,
                      albedo_tex="leaf_albedo_a.png", alpha_tex="leaf_alpha.png", opacity_threshold=0.45, wrap_mode="clamp"))
    parts.append(_mat("LeafB", (0.24, 0.38, 0.13), roughness=0.66,
                      albedo_tex="leaf_albedo_b.png", alpha_tex="leaf_alpha.png", opacity_threshold=0.45, wrap_mode="clamp"))
    parts.append(_mat("LeafC", (0.28, 0.36, 0.14), roughness=0.70,
                      albedo_tex="leaf_albedo_c.png", alpha_tex="leaf_alpha.png", opacity_threshold=0.45, wrap_mode="clamp"))
    parts.append(_mat("FacadeA", (0.72, 0.70, 0.65), roughness=0.82, albedo_tex="facade_a.png"))
    parts.append(_mat("FacadeB", (0.60, 0.64, 0.66), roughness=0.80, albedo_tex="facade_b.png"))
    parts.append(_mat("BldgRoof", (0.34, 0.22, 0.18), roughness=0.78))
    parts.append(_mat("DistantHill", (0.42, 0.52, 0.58), roughness=0.98))
    for ph in PHASE_NAMES:
        parts.append(_mat(f"Phase{ph}", PHASE_COLORS_RGB[ph], metallic=0.85, roughness=0.22))
    parts.append("    }\n\n    def Xform \"Geometry\"\n    {")

    # 1. Vast 800x800 m textured grass ground (reaches -1.4 deg horizon from z=9.75 m; no dark grey gap)
    parts.append(_box_mesh("GrassGround", (0.0, 0.0, 0.008), (800.0, 800.0, 0.016), "/OutdoorEnv/Looks/Grass", tile_m=6.0, collider=False))

    # 2. 600 m 2-lane dark asphalt road (y = 0.62..7.82 m) + concrete sidewalk (pole at y=0) + curbs + markings
    parts.append(_box_mesh("AsphaltRoad", (0.0, 4.22, 0.020), (600.0, 7.20, 0.016), "/OutdoorEnv/Looks/Asphalt", tile_m=3.4, collider=False))
    parts.append(_box_mesh("CurbSouth", (0.0, 0.52, 0.075), (600.0, 0.20, 0.14), "/OutdoorEnv/Looks/Concrete", tile_m=2.0, collider=False))
    parts.append(_box_mesh("CurbNorth", (0.0, 7.92, 0.075), (600.0, 0.20, 0.14), "/OutdoorEnv/Looks/Concrete", tile_m=2.0, collider=False))
    parts.append(_box_mesh("PoleShoulder", (0.0, -0.35, 0.045), (600.0, 1.60, 0.08), "/OutdoorEnv/Looks/Concrete", tile_m=2.2, collider=False))
    parts.append(_box_mesh("LineEdgeS", (0.0, 0.98, 0.032), (600.0, 0.12, 0.005), "/OutdoorEnv/Looks/RoadWhite", collider=False))
    parts.append(_box_mesh("LineEdgeN", (0.0, 7.46, 0.032), (600.0, 0.12, 0.005), "/OutdoorEnv/Looks/RoadWhite", collider=False))
    for k, xd in enumerate(range(-270, 279, 9)):
        parts.append(_box_mesh(f"LineCenter_{k}", (float(xd), 4.22, 0.032), (3.8, 0.13, 0.005), "/OutdoorEnv/Looks/RoadYellow", collider=False))

    # 3. Neighboring concrete poles at x = +/-22, +/-44, +/-66, +/-88 m + sagged continuation conductors
    for k, xp in enumerate((-88.0, -66.0, -44.0, -22.0, 22.0, 44.0, 66.0, 88.0)):
        parts.append(_revolve_mesh(
            f"NeighborPole_{k}", [(POLE_R_BASE_M, 0.0), (POLE_R_TOP_M, POLE_HEIGHT_M)],
            10, (xp, 0.0, 0.0), "/OutdoorEnv/Looks/Concrete", uv_u=1.5, uv_v=8.0, collider=False,
        ))
        parts.append(_box_mesh(f"NeighborXarm_{k}", (xp + MAIN_XARM_X, 0.0, MAIN_XARM_Z), (MAIN_XARM_SECTION, MAIN_XARM_LEN_Y, MAIN_XARM_SECTION), "/OutdoorEnv/Looks/GalvSteel", tile_m=0.5, collider=False))
        for ph in PHASE_NAMES:
            bx, by, bz = INSULATOR_BASES[ph]
            parts.append(_cyl(f"NeighborIns_{k}_{ph}", (xp + bx, by, bz + 0.5 * INSULATOR_HEIGHT_M), 0.065, INSULATOR_HEIGHT_M, "Z", "/OutdoorEnv/Looks/Porcelain", collider=False))

    for ph in PHASE_NAMES:
        cy, cz = CONDUCTOR_YZ[ph]
        for sname, x0, x1 in (("Neg", -88.0, -CONDUCTOR_SPAN_HALF_X), ("Pos", CONDUCTOR_SPAN_HALF_X, 88.0)):
            xs = np.linspace(x0, x1, 56)
            pts_w = [(float(x), cy, _conductor_z(float(x), cz)) for x in xs]
            parts.append(_tube_along_points(f"ConductorExt_{ph}_{sname}", pts_w, CONDUCTOR_RADIUS_M, f"/OutdoorEnv/Looks/Phase{ph}", n_seg=6))

    # 4. Streetlights along north curb (Poly Haven CC0 native USD when aligned; else procedural cobra-head)
    if "street_lamp_01" in cc0:
        rel, sc, _, _ = _cc0_scaled("street_lamp_01", 7.8)
        for k, xl in enumerate((-48.0, -20.0, 16.0, 44.0, 72.0)):
            parts.append(_cc0_instance(f"StreetLamp_CC0_{k}", rel, (xl, 8.45, 0.0), sc, yaw_deg=180.0))
    else:
        for k, xl in enumerate((-48.0, -20.0, 16.0, 44.0, 72.0)):
            parts.append(_cyl(f"StreetLightMast_{k}", (xl, 8.45, 3.85), 0.068, 7.70, "Z", "/OutdoorEnv/Looks/GalvSteel", collider=False))
            parts.append(_seg_cyl(f"StreetLightArm_{k}", (xl, 8.45, 7.55), (xl, 6.85, 8.05), 0.032, "/OutdoorEnv/Looks/GalvSteel", collider=False))
            parts.append(_box_mesh(f"StreetLightHead_{k}", (xl, 6.72, 8.08), (0.28, 0.52, 0.12), "/OutdoorEnv/Looks/DarkSteel", collider=False))

    # 5. Instanced Poly Haven CC0 trees (when aligned) + 28 low shrubs, or procedural branching trees + shrubs
    tree_ids = [aid for aid in ("island_tree_01", "island_tree_02") if aid in cc0]
    if tree_ids:
        rng_t = np.random.default_rng(31415)
        t_idx = 0
        for side_y in (-20.0, -34.0, 21.0, 35.0):
            for xt in range(-62, 68, 15):
                tx = float(xt) + float(rng_t.uniform(-3.8, 3.8))
                ty = side_y + float(rng_t.uniform(-3.5, 3.5))
                if ty > 10.0 and -12.0 < tx < 2.0 and ty < 24.0:
                    continue
                aid = tree_ids[t_idx % len(tree_ids)]
                th = float(rng_t.uniform(8.0, 12.5))
                yaw = float(rng_t.uniform(0.0, 360.0))
                rel, sc, _, _ = _cc0_scaled(aid, th)
                parts.append(_cc0_instance(f"Tree_CC0_{t_idx}", rel, (tx, ty, 0.0), sc, yaw_deg=yaw))
                t_idx += 1
        parts.extend(_build_realistic_trees_and_shrubs(include_trees=False))
    else:
        parts.extend(_build_realistic_trees_and_shrubs(include_trees=True))

    # 5b. Optional instanced CC0 street & work-zone props (only emitted when aligned in manifest.json)
    if "concrete_road_barrier" in cc0:
        rel, sc, sxs, sys_ = _cc0_scaled("concrete_road_barrier", 0.85)
        yaw = 0.0 if sys_ >= sxs else 90.0
        for k, xb in enumerate((-0.8, 11.2)):
            parts.append(_cc0_instance(f"RoadBarrier_CC0_{k}", rel, (xb, 2.60, 0.028), sc, yaw_deg=yaw))
    if "modular_chainlink_fence" in cc0:
        rel, sc, sxs, sys_ = _cc0_scaled("modular_chainlink_fence", 2.0)
        yaw = 0.0 if sxs >= sys_ else 90.0
        step = max(max(sxs, sys_) * 0.98, 1.0)
        n_panels = int(math.floor(96.0 / step)) + 1
        for k in range(n_panels):
            xf = -48.0 + k * step
            if xf > 48.0 + 0.5 * step:
                break
            parts.append(_cc0_instance(f"FenceS_CC0_{k}", rel, (xf, -16.5, 0.016), sc, yaw_deg=yaw))
            parts.append(_cc0_instance(f"FenceN_CC0_{k}", rel, (xf, 18.0, 0.016), sc, yaw_deg=yaw))
    if "power_box_01" in cc0:
        rel, sc, _, _ = _cc0_scaled("power_box_01", 1.45)
        parts.append(_cc0_instance("PowerBox_CC0_0", rel, (-10.5, -0.55, 0.085), sc, yaw_deg=0.0))
    if "utility_box_01" in cc0:
        rel, sc, _, _ = _cc0_scaled("utility_box_01", 1.35)
        parts.append(_cc0_instance("UtilityBox_CC0_0", rel, (14.5, -0.55, 0.085), sc, yaw_deg=0.0))
    if "fire_hydrant" in cc0:
        rel, sc, _, _ = _cc0_scaled("fire_hydrant", 0.78)
        for k, xh in enumerate((-4.2, 11.8)):
            parts.append(_cc0_instance(f"FireHydrant_CC0_{k}", rel, (xh, 0.15, 0.085), sc, yaw_deg=0.0))

    # 6. Textured low-rise buildings with windows & shutters (strictly |y| >= 32 m)
    bldg_specs = [
        (-36.0, -36.0, 15.0, 10.0, 6.6, "FacadeA"),
        (-10.0, -40.0, 19.0, 11.5, 8.4, "FacadeB"),
        (22.0, -37.0, 16.0, 10.0, 6.8, "FacadeA"),
        (50.0, -42.0, 18.0, 11.0, 7.6, "FacadeB"),
        (-32.0, 36.0, 17.0, 10.5, 7.2, "FacadeB"),
        (4.0, 40.0, 20.0, 12.0, 8.6, "FacadeA"),
        (36.0, 37.0, 16.0, 9.5, 6.4, "FacadeB"),
    ]
    for k, (bx, by, bw, bd, bh, bmat) in enumerate(bldg_specs):
        parts.append(_box_mesh(f"DistBldg_{k}", (bx, by, 0.5 * bh), (bw, bd, bh), f"/OutdoorEnv/Looks/{bmat}", tile_m=6.8, collider=False))
        parts.append(_box_mesh(f"DistRoof_{k}", (bx, by, bh + 0.24), (bw + 0.6, bd + 0.6, 0.48), "/OutdoorEnv/Looks/BldgRoof", tile_m=3.0, collider=False))

    # 7. Distant rolling 360-deg hazy hill ridge
    parts.append(_build_distant_hill_ring(radius=340.0, n_seg=120))

    parts.append("    }\n}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def write_full_scene_usd(path: str) -> None:
    """Combined stage file for direct opening in the Isaac Sim GUI."""
    cx, cy, cz = CLAMP_TARGET_POS
    rx, ry, rz = ROBOT_BASE_POS
    fy = FCO_PHASE_Y["C"]
    ang_deg = math.degrees(FCO_ANGLE_CLOSED_RAD)
    content = USD_HEADER.format(default_prim="World") + f"""
def Xform "World"
{{
    def DomeLight "DomeLight"
    {{
        float inputs:intensity = 1250
        asset inputs:texture:file = @../textures/sky_daylight.hdr@
        token inputs:texture:format = "latlong"
    }}
    def DistantLight "SunLight"
    {{
        float inputs:intensity = 2600
        float inputs:angle = 1.8
        color3f inputs:color = (1.0, 0.94, 0.84)
        float3 xformOp:rotateXYZ = (-14.8, 43.8, 0.0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def Xform "OutdoorEnv" (
        prepend references = @./env_outdoor.usda@
    ) {{}}
    def Xform "Pole" (
        prepend references = @./pole_22kv.usda@
    ) {{}}
    def Xform "FCOPhaseC" (
        prepend references = @./fco_fuse_tube_c.usda@
    )
    {{
        double3 xformOp:translate = ({FCO_HINGE_X:.4f}, {fy:.4f}, {FCO_HINGE_Z:.4f})
        float3 xformOp:rotateXYZ = (0.0, {ang_deg:.2f}, 0.0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }}
    def Xform "HotlineClamp" (
        prepend references = @./hotline_clamp.usda@
    )
    {{
        double3 xformOp:translate = ({cx:.4f}, {cy:.4f}, {cz:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
    def Xform "FRPHotStick" (
        prepend references = @./frp_hotstick.usda@
    )
    {{
        double3 xformOp:translate = ({rx - 0.35:.4f}, {ry - 0.18:.4f}, {rz + 0.35:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
}}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 1:1 USD ASCII assets (and optional procedural PBR textures).")
    parser.add_argument("--usd-only", action="store_true", help="Rebuild only .usda files (preserve existing textures).")
    args = parser.parse_args()

    os.makedirs(ASSETS_USD_DIR, exist_ok=True)
    if not args.usd_only:
        tex_files = generate_all_textures(ASSETS_TEX_DIR)
        print(f"[TEX] Generated {len(tex_files)} procedural PBR textures & HDRI in {ASSETS_TEX_DIR}")

    cad_expected = (
        "hotline_clamp.usdc",
        "fco_fuse_tube_c.usdc",
        "fco_hood_hardware.usdc",
        "frp_bucket_pedestal.usdc",
        "bucket_truck.usdc",
    )
    cad_found = sum(1 for fn in cad_expected if _has_cad(fn))
    cc0_found = len(_load_cc0_manifest())
    print(f"[USD] Active external assets: cad={cad_found}/{len(cad_expected)}, cc0_models={cc0_found}")

    files = {
        "pole_22kv.usda": write_pole_usd,
        "hotline_clamp.usda": write_clamp_usd,
        "fco_fuse_tube_c.usda": write_fco_tube_usd,
        "frp_hotstick.usda": write_hotstick_usd,
        "arc_flash.usda": write_arc_flash_usd,
        "env_outdoor.usda": write_env_outdoor_usd,
        "hv22kv_full_scene.usda": write_full_scene_usd,
    }
    for fname, fn in files.items():
        out = os.path.join(ASSETS_USD_DIR, fname)
        fn(out)
        print(f"[USD] Generated {out} ({os.path.getsize(out):,} bytes)")


if __name__ == "__main__":
    main()
