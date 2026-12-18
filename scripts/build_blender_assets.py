#!/usr/bin/env python3
"""Build CAD-grade, beveled, smooth-shaded 1:1 USD (.usdc) assets using Blender 4.2+ (headless bpy).

Usage:
    blender --background --python scripts/build_blender_assets.py -- --out assets/cad [--preview /tmp/prev]

Exports (Z-up, right-handed, meters — matching Isaac Sim and `hv22kv/constants.py`):
    - `hotline_clamp.usdc`        : 22 kV C-jaw bronze clamp, helical compression spring, eyebolt, curved lead.
    - `fco_fuse_tube_c.usdc`      : Phase C FCO fuse tube (origin at bottom hinge pin, +Z to 0.38 m), brass pull-ring.
    - `fco_hood_hardware.usdc`    : 24 kV curved bronze FCO upper rain-hood, contact clips, loadbreak horn & bolts.
    - `frp_bucket_pedestal.usdc`  : Molded rounded FRP aerial bucket, console, rail & bolted UR10e riser pedestal.
    - `bucket_truck.usdc`         : Cab-over EVN-style 6-wheel utility truck, lockers, 4 outriggers, box boom & cones.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import (
    ASSETS_CAD_DIR,
    ASSETS_TEX_DIR,
    BUCKET_CENTER_XY,
    BUCKET_FLOOR_Z,
    BUCKET_SIZE_XYZ,
    FCO_TUBE_LEN_M,
    FCO_TUBE_RADIUS_M,
    ROBOT_BASE_POS,
)

ROAD_TOP_Z = 0.028  # Matches AsphaltRoad top face in env_outdoor.usda


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Export CAD-grade HV22kV Blender 4.2 assets to .usdc.")
    p.add_argument("--out", type=str, default=ASSETS_CAD_DIR, help="Output directory for .usdc files.")
    p.add_argument("--preview", type=str, default="", help="Optional directory to render Cycles CPU preview PNGs.")
    return p.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def _make_mat(
    name: str,
    rgba: Tuple[float, float, float],
    metallic: float = 0.0,
    roughness: float = 0.4,
    coat: float = 0.0,
    coat_rough: float = 0.08,
    emissive: Tuple[float, float, float] | None = None,
    emissive_strength: float = 0.0,
    image_path: str | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*rgba, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs and coat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
    if emissive is not None and emissive_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emissive, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emissive_strength
    if image_path and os.path.isfile(image_path):
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(image_path, check_existing=True)
        img.pack()
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_palette() -> Dict[str, bpy.types.Material]:
    haz_path = os.path.join(ASSETS_TEX_DIR, "hazard_stripe.png")
    return {
        "bronze": _make_mat("Mat_Bronze", (0.76, 0.50, 0.16), metallic=0.92, roughness=0.24),
        "brass": _make_mat("Mat_Brass", (0.86, 0.68, 0.20), metallic=0.92, roughness=0.20),
        "copper": _make_mat("Mat_Copper", (0.84, 0.42, 0.22), metallic=0.94, roughness=0.22),
        "steel": _make_mat("Mat_Steel", (0.74, 0.77, 0.80), metallic=0.92, roughness=0.24),
        "chrome": _make_mat("Mat_Chrome", (0.90, 0.92, 0.94), metallic=0.98, roughness=0.06),
        "dark_steel": _make_mat("Mat_DarkSteel", (0.14, 0.16, 0.19), metallic=0.82, roughness=0.40),
        "galv": _make_mat("Mat_GalvSteel", (0.58, 0.62, 0.66), metallic=0.86, roughness=0.34),
        "rim_silver": _make_mat("Mat_RimSilver", (0.68, 0.70, 0.73), metallic=0.78, roughness=0.30, coat=0.25),
        "rubber": _make_mat("Mat_Rubber", (0.045, 0.048, 0.052), metallic=0.0, roughness=0.86),
        "rubber_gloss": _make_mat("Mat_RubberTrim", (0.03, 0.03, 0.035), metallic=0.0, roughness=0.52),
        "truck_white": _make_mat("Mat_TruckWhite", (0.84, 0.86, 0.87), metallic=0.06, roughness=0.24, coat=0.65, coat_rough=0.06),
        "truck_blue": _make_mat("Mat_TruckBlue", (0.04, 0.19, 0.50), metallic=0.22, roughness=0.26, coat=0.65, coat_rough=0.06),
        "cab_glass": _make_mat("Mat_CabGlass", (0.03, 0.06, 0.09), metallic=0.18, roughness=0.04, coat=1.0, coat_rough=0.02),
        "frp_orange": _make_mat("Mat_FRPOrange", (0.90, 0.36, 0.02), metallic=0.0, roughness=0.24, coat=0.45),
        "frp_bucket": _make_mat("Mat_FRPBucket", (0.82, 0.83, 0.80), metallic=0.0, roughness=0.30, coat=0.30),
        "fuse_red": _make_mat("Mat_FuseRed", (0.76, 0.16, 0.05), metallic=0.02, roughness=0.26, coat=0.42),
        "safety_yellow": _make_mat("Mat_SafetyYellow", (0.92, 0.68, 0.02), metallic=0.0, roughness=0.28, coat=0.30),
        "cone_orange": _make_mat("Mat_ConeOrange", (0.96, 0.24, 0.02), metallic=0.0, roughness=0.36),
        "refl_white": _make_mat("Mat_ReflWhite", (0.94, 0.95, 0.96), metallic=0.15, roughness=0.18, emissive=(0.95, 0.95, 0.95), emissive_strength=0.35),
        "headlight": _make_mat("Mat_Headlight", (1.0, 0.98, 0.92), roughness=0.08, emissive=(1.0, 0.96, 0.86), emissive_strength=4.5),
        "amber_led": _make_mat("Mat_AmberLED", (1.0, 0.56, 0.02), roughness=0.12, emissive=(1.0, 0.52, 0.02), emissive_strength=4.2),
        "taillight": _make_mat("Mat_Taillight", (0.92, 0.05, 0.03), roughness=0.12, emissive=(0.95, 0.06, 0.03), emissive_strength=3.6),
        "estop_red": _make_mat("Mat_EStopRed", (0.88, 0.06, 0.04), roughness=0.22, coat=0.45),
        "hazard": _make_mat("Mat_HazardStripe", (0.88, 0.68, 0.06), roughness=0.36, image_path=haz_path),
    }


def _link(name: str, mesh: bpy.types.Mesh, mat: bpy.types.Material, loc=(0, 0, 0), rot=(0, 0, 0), smooth: bool = True) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = Euler(rot, "XYZ")
    if mat is not None:
        obj.data.materials.append(mat)
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
    return obj


def _add_bevel(obj: bpy.types.Object, width: float, segments: int = 3, angle_deg: float = 30.0) -> None:
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_deg)
    mod.harden_normals = False
    wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    wn.keep_sharp = False


def _box(name: str, center, size, mat, rot=(0, 0, 0), bevel: float = 0.0, segs: int = 2, box_uv: bool = False) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    if box_uv:
        uv_layer = bm.loops.layers.uv.new("st")
        for f in bm.faces:
            n = f.normal
            for loop in f.loops:
                co = loop.vert.co
                if abs(n.x) > 0.7:
                    loop[uv_layer].uv = (co.y / max(size[1], 1e-4) + 0.5, co.z / max(size[2], 1e-4) + 0.5)
                elif abs(n.y) > 0.7:
                    loop[uv_layer].uv = (co.x / max(size[0], 1e-4) + 0.5, co.z / max(size[2], 1e-4) + 0.5)
                else:
                    loop[uv_layer].uv = (co.x / max(size[0], 1e-4) + 0.5, co.y / max(size[1], 1e-4) + 0.5)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = _link(name, mesh, mat, loc=center, rot=rot, smooth=(bevel > 0.0))
    if bevel > 0.0:
        _add_bevel(obj, bevel, segments=segs)
    return obj


def _cyl(name: str, center, r1: float, r2: float, depth: float, mat, segs: int = 24, rot=(0, 0, 0), bevel: float = 0.0) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = _link(name, mesh, mat, loc=center, rot=rot, smooth=True)
    if bevel > 0.0:
        _add_bevel(obj, bevel, segments=2)
    return obj


def _torus(name: str, center, major_r: float, minor_r: float, mat, maj_seg: int = 32, min_seg: int = 12, rot=(0, 0, 0)) -> bpy.types.Object:
    bm = bmesh.new()
    verts = []
    for i in range(maj_seg):
        th = 2.0 * math.pi * i / maj_seg
        ct, st = math.cos(th), math.sin(th)
        ring = []
        for j in range(min_seg):
            ph = 2.0 * math.pi * j / min_seg
            cp, sp = math.cos(ph), math.sin(ph)
            r = major_r + minor_r * cp
            ring.append(bm.verts.new((r * ct, r * st, minor_r * sp)))
        verts.append(ring)
    for i in range(maj_seg):
        inext = (i + 1) % maj_seg
        for j in range(min_seg):
            jnext = (j + 1) % min_seg
            bm.faces.new((verts[i][j], verts[inext][j], verts[inext][jnext], verts[i][jnext]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return _link(name, mesh, mat, loc=center, rot=rot, smooth=True)


def _extrude_profile_y(name: str, pts_xz: Sequence[Tuple[float, float]], width_y: float, center, mat, bevel: float = 0.0, segs: int = 3) -> bpy.types.Object:
    """Extrude a closed 2D (x, z) profile symmetrically along Y from -width_y/2 to +width_y/2."""
    bm = bmesh.new()
    hy = 0.5 * width_y
    v_front = [bm.verts.new((x, -hy, z)) for x, z in pts_xz]
    bm.faces.new(v_front)
    ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=(0.0, width_y, 0.0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = _link(name, mesh, mat, loc=center, smooth=(bevel > 0.0))
    if bevel > 0.0:
        _add_bevel(obj, bevel, segments=segs)
    return obj


def _extrude_profile_x(name: str, pts_yz: Sequence[Tuple[float, float]], width_x: float, center, mat, bevel: float = 0.0, segs: int = 2) -> bpy.types.Object:
    bm = bmesh.new()
    hx = 0.5 * width_x
    v0 = [bm.verts.new((-hx, y, z)) for y, z in pts_yz]
    bm.faces.new(v0)
    ret = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    ext_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_verts, vec=(width_x, 0.0, 0.0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = _link(name, mesh, mat, loc=center, smooth=(bevel > 0.0))
    if bevel > 0.0:
        _add_bevel(obj, bevel, segments=segs)
    return obj


def _curve_tube(name: str, pts: Sequence[Tuple[float, float, float]], radius: float, mat, res: int = 8, bevel_res: int = 4, nurbs: bool = True) -> bpy.types.Object:
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = bevel_res
    cu.resolution_u = res
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS" if nurbs else "POLY")
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    if nurbs:
        sp.use_endpoint_u = True
        sp.order_u = min(4, len(pts))
    obj = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    # Convert curve to mesh for deterministic USD normals/export
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    return obj


def _seg_beam(name: str, p0, p1, size_wh: Tuple[float, float], mat, bevel: float = 0.014) -> bpy.types.Object:
    v0, v1 = Vector(p0), Vector(p1)
    d = v1 - v0
    length = d.length
    mid = 0.5 * (v0 + v1)
    rot_q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    return _box(name, mid, (size_wh[0], size_wh[1], length), mat, rot=rot_q.to_euler("XYZ"), bevel=bevel, segs=2)


def _seg_cyl(name: str, p0, p1, r: float, mat, segs: int = 18) -> bpy.types.Object:
    v0, v1 = Vector(p0), Vector(p1)
    d = v1 - v0
    mid = 0.5 * (v0 + v1)
    rot_q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    return _cyl(name, mid, r, r, d.length, mat, segs=segs, rot=rot_q.to_euler("XYZ"))


def _helix_pts(center, radius: float, z0: float, z1: float, turns: float, steps_per_turn: int = 16) -> List[Tuple[float, float, float]]:
    n = int(turns * steps_per_turn) + 1
    cx, cy = center[0], center[1]
    return [
        (cx + radius * math.cos(2.0 * math.pi * turns * i / (n - 1)),
         cy + radius * math.sin(2.0 * math.pi * turns * i / (n - 1)),
         z0 + (z1 - z0) * i / (n - 1))
        for i in range(n)
    ]


def _export_selected(objs: List[bpy.types.Object], filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.usd_export(
        filepath=filepath,
        selected_objects_only=True,
        export_materials=True,
        generate_preview_surface=True,
        export_normals=True,
        export_uvmaps=True,
        export_textures=True,
        overwrite_textures=True,
        relative_paths=True,
        evaluation_mode="RENDER",
        root_prim_path="/root",
    )
    print(f"[Blender] Exported {filepath} ({os.path.getsize(filepath):,} bytes)")


def _build_hotline_clamp(pal: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    """22 kV cast-bronze hot-line tap clamp, origin (0,0,0) at Phase C conductor axis (along X)."""
    objs: List[bpy.types.Object] = []
    # Sculpted bronze C-jaw hook in YZ plane (wraps around conductor at (0,0,0), r=0.008 m)
    jaw_yz = [
        (-0.024, -0.028), (0.026, -0.028), (0.032, -0.010), (0.028, 0.020),
        (0.014, 0.038), (-0.010, 0.038), (-0.024, 0.024), (-0.024, 0.008),
        (-0.011, 0.006), (-0.010, 0.018), (0.002, 0.022), (0.013, 0.015),
        (0.014, -0.006), (-0.008, -0.012), (-0.024, -0.012),
    ]
    objs.append(_extrude_profile_x("Clamp_CJaw", jaw_yz, 0.056, (0, 0, 0), pal["bronze"], bevel=0.0035, segs=2))
    # Sliding lower keeper jaw with beveled contact saddle
    objs.append(_box("Clamp_Keeper", (0, 0.001, -0.012), (0.044, 0.022, 0.012), pal["brass"], bevel=0.0025))
    objs.append(_cyl("Clamp_Boss", (0, 0, -0.034), 0.017, 0.019, 0.018, pal["bronze"], segs=20, bevel=0.002))
    # Stainless threaded eyebolt shaft + rolled thread rings + hex collar nut
    objs.append(_cyl("Clamp_EyeboltShaft", (0, 0, -0.072), 0.0068, 0.0068, 0.092, pal["steel"], segs=18))
    for k in range(11):
        zt = -0.036 - k * 0.0046
        objs.append(_torus(f"Clamp_Thread_{k}", (0, 0, zt), 0.0072, 0.0012, pal["chrome"], maj_seg=18, min_seg=6))
    objs.append(_cyl("Clamp_HexNut", (0, 0, -0.088), 0.014, 0.014, 0.011, pal["steel"], segs=6, bevel=0.0015))
    # True helical compression spring coil around shaft
    objs.append(_curve_tube("Clamp_Spring", _helix_pts((0, 0), 0.0145, -0.040, -0.080, turns=6.5, steps_per_turn=14), 0.0022, pal["chrome"], res=3, bevel_res=3, nurbs=False))
    # Forged bottom eye-ring (for shotgun hotstick hook)
    objs.append(_torus("Clamp_EyeRing", (0, 0, -0.128), 0.019, 0.0052, pal["steel"], maj_seg=28, min_seg=10, rot=(0, math.pi / 2, 0)))
    # Side tap terminal lug + 2 hex bolts + copper crimp sleeve + curved black insulated drop lead
    objs.append(_box("Clamp_TapLug", (-0.036, 0.016, -0.018), (0.022, 0.026, 0.034), pal["bronze"], bevel=0.0025))
    for k, zt in enumerate((-0.010, -0.026)):
        objs.append(_cyl(f"Clamp_LugBolt_{k}", (-0.036, 0.031, zt), 0.006, 0.006, 0.010, pal["steel"], segs=6, rot=(math.pi / 2, 0, 0)))
    objs.append(_cyl("Clamp_Crimp", (-0.036, 0.016, -0.042), 0.010, 0.009, 0.022, pal["copper"], segs=16, bevel=0.0015))
    lead_pts = [(-0.036, 0.016, -0.048), (-0.055, 0.022, -0.105), (-0.115, 0.028, -0.185), (-0.175, 0.022, -0.290)]
    objs.append(_curve_tube("Clamp_TapLead", lead_pts, 0.0072, pal["rubber_gloss"], res=8, bevel_res=4))
    return objs


def _build_fco_fuse_tube(pal: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    """24 kV Phase C FCO expulsion fuse tube; origin (0,0,0) = bottom hinge pin, +Z to 0.38 m."""
    objs: List[bpy.types.Object] = []
    h = FCO_TUBE_LEN_M
    r = FCO_TUBE_RADIUS_M
    objs.append(_cyl("FCO_TubeBody", (0, 0, 0.5 * h), r, r, h - 0.02, pal["fuse_red"], segs=28, bevel=0.002))
    # Subtle yellow rating band near center
    objs.append(_cyl("FCO_Band", (0, 0, 0.55 * h), r + 0.0012, r + 0.0012, 0.026, pal["safety_yellow"], segs=28))
    # Upper brass ferrule + knurled collar + buttonhead contact cap + pull-ring centered at (0.020, 0, h)
    objs.append(_cyl("FCO_TopFerrule", (0, 0, h - 0.024), r + 0.0045, r + 0.0045, 0.052, pal["brass"], segs=28, bevel=0.0025))
    objs.append(_cyl("FCO_TopCap", (0, 0, h + 0.008), r + 0.008, r + 0.005, 0.018, pal["copper"], segs=24, bevel=0.0025))
    objs.append(_box("FCO_RingLug", (0.015, 0, h - 0.014), (0.024, 0.014, 0.024), pal["brass"], bevel=0.0025))
    objs.append(_torus("FCO_PullRing", (0.020, 0.0, h), 0.024, 0.0050, pal["brass"], maj_seg=28, min_seg=10, rot=(math.pi / 2, 0, 0)))
    # Lower cast bronze trunnion + dual pivot ears + stainless hinge pin + flipper arm
    objs.append(_cyl("FCO_BotFerrule", (0, 0, 0.026), r + 0.0045, r + 0.0045, 0.048, pal["brass"], segs=28, bevel=0.0025))
    for k, sy in enumerate((-0.018, 0.018)):
        objs.append(_box(f"FCO_TrunnionEar_{k}", (-0.002, sy, 0.006), (0.036, 0.008, 0.034), pal["bronze"], bevel=0.002))
    objs.append(_cyl("FCO_HingePin", (0, 0, 0), 0.0065, 0.0065, 0.052, pal["chrome"], segs=18, rot=(math.pi / 2, 0, 0), bevel=0.001))
    objs.append(_box("FCO_Flipper", (0.018, 0, -0.014), (0.012, 0.010, 0.042), pal["steel"], rot=(0, -0.45, 0), bevel=0.0015))
    return objs


def _build_fco_hood_hardware(pal: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    """24 kV curved bronze FCO upper rain-hood, contact clips & loadbreak hook; origin = ring_top."""
    objs: List[bpy.types.Object] = []
    # Curved arching rain-hood in XZ plane
    hood_xz = [
        (-0.072, -0.018), (-0.058, -0.018), (-0.052, 0.018), (-0.018, 0.032),
        (0.020, 0.026), (0.036, 0.008), (0.028, 0.002), (0.014, 0.017),
        (-0.018, 0.022), (-0.044, 0.012), (-0.048, -0.026), (-0.072, -0.026),
    ]
    objs.append(_extrude_profile_y("FCO_RainHood", hood_xz, 0.052, (0, 0, 0), pal["bronze"], bevel=0.0025, segs=2))
    # Dual silver-plated spring contact clip blades
    for k, sy in enumerate((-0.016, 0.016)):
        objs.append(_box(f"FCO_ClipBlade_{k}", (-0.012, sy, 0.002), (0.052, 0.004, 0.024), pal["chrome"], bevel=0.001))
    # Loadbreak horn hooks (both sides)
    for k, sy in enumerate((-0.030, 0.030)):
        horn = [(-0.020, sy, 0.020), (0.008, sy, 0.036), (0.032, sy, 0.030)]
        objs.append(_curve_tube(f"FCO_LoadbreakHorn_{k}", horn, 0.004, pal["steel"], res=6, bevel_res=3))
    # Terminal mounting pad + 2 hex bolts
    objs.append(_box("FCO_TopPad", (-0.058, 0, 0.030), (0.034, 0.038, 0.010), pal["brass"], bevel=0.002))
    for k, sy in enumerate((-0.010, 0.010)):
        objs.append(_cyl(f"FCO_TopBolt_{k}", (-0.058, sy, 0.040), 0.006, 0.006, 0.012, pal["steel"], segs=6))
    return objs


def _build_frp_bucket_and_pedestal(pal: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    """Molded rounded-corner fiberglass aerial bucket & bolted UR10e riser pedestal (world coordinates)."""
    objs: List[bpy.types.Object] = []
    bx, by = BUCKET_CENTER_XY
    sx, sy, sz = BUCKET_SIZE_XYZ
    z0 = BUCKET_FLOOR_Z
    z_top = z0 + sz  # strictly below lowest UR10e wrist height

    # Outer molded shell (slightly tapered upward) with rounded corners & hollow interior via Solidify
    bm = bmesh.new()
    hxb, hyb = 0.47 * sx, 0.47 * sy
    hxt, hyt = 0.51 * sx, 0.51 * sy
    vb = [bm.verts.new((-hxb, -hyb, 0)), bm.verts.new((hxb, -hyb, 0)), bm.verts.new((hxb, hyb, 0)), bm.verts.new((-hxb, hyb, 0))]
    vt = [bm.verts.new((-hxt, -hyt, sz)), bm.verts.new((hxt, -hyt, sz)), bm.verts.new((hxt, hyt, sz)), bm.verts.new((-hxt, hyt, sz))]
    bm.faces.new(vb[::-1])  # floor (open top!)
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((vb[i], vb[j], vt[j], vt[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Bucket_Shell")
    bm.to_mesh(mesh)
    bm.free()
    shell = _link("Bucket_Shell", mesh, pal["frp_bucket"], loc=(bx, by, z0), smooth=True)
    bev = shell.modifiers.new("CornerBevel", "BEVEL")
    bev.width = 0.11
    bev.segments = 5
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(40.0)
    sol = shell.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.048
    sol.offset = 1.0  # thicken outward so interior stays spacious
    sol.use_even_offset = True
    objs.append(shell)

    # Rolled rounded safety lip around top perimeter (exact z_top, symmetric on all 4 sides)
    lip_pts = [
        (bx - hxt + 0.08, by - hyt - 0.02, z_top), (bx + hxt - 0.08, by - hyt - 0.02, z_top),
        (bx + hxt + 0.02, by - hyt + 0.08, z_top), (bx + hxt + 0.02, by + hyt - 0.08, z_top),
        (bx + hxt - 0.08, by + hyt + 0.02, z_top), (bx - hxt + 0.08, by + hyt + 0.02, z_top),
        (bx - hxt - 0.02, by + hyt - 0.08, z_top), (bx - hxt - 0.02, by - hyt + 0.08, z_top),
    ]
    cu = bpy.data.curves.new("Bucket_RolledRim", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.042
    cu.bevel_resolution = 5
    sp = cu.splines.new("NURBS")
    sp.points.add(len(lip_pts) - 1)
    for i, (x, y, z) in enumerate(lip_pts):
        sp.points[i].co = (x, y, z, 1.0)
    sp.use_cyclic_u = True
    rim_obj = bpy.data.objects.new("Bucket_RolledRim", cu)
    bpy.context.collection.objects.link(rim_obj)
    rim_obj.data.materials.append(pal["frp_bucket"])
    bpy.ops.object.select_all(action="DESELECT")
    rim_obj.select_set(True)
    bpy.context.view_layer.objects.active = rim_obj
    bpy.ops.object.convert(target="MESH")
    rim_obj = bpy.context.active_object
    rim_obj.data.polygons.foreach_set("use_smooth", [True] * len(rim_obj.data.polygons))
    objs.append(rim_obj)

    # Upper yellow/black hazard chevron stripe strips flush against the outward-solidified tapered outer wall
    # Inner shell half-size at hz_z (t = (sz - 0.13) / sz) is ~0.503 * s; Solidify adds 0.048 m outward (+ 0.003 m half-strip + 0.001 m clearance).
    hz_z = z_top - 0.13
    taper_ax = math.atan2(0.04 * sx, sz)
    taper_ay = math.atan2(0.04 * sy, sz)
    hx_out = 0.503 * sx + 0.052
    hy_out = 0.503 * sy + 0.052
    objs.append(_box("Bucket_HazardN", (bx + hx_out, by, hz_z), (0.006, sy - 0.28, 0.072), pal["hazard"], rot=(0, taper_ax, 0), box_uv=True))
    objs.append(_box("Bucket_HazardS", (bx - hx_out, by, hz_z), (0.006, sy - 0.28, 0.072), pal["hazard"], rot=(0, -taper_ax, 0), box_uv=True))
    objs.append(_box("Bucket_HazardE", (bx, by + hy_out, hz_z), (sx - 0.28, 0.006, 0.072), pal["hazard"], rot=(-taper_ay, 0, 0), box_uv=True))
    objs.append(_box("Bucket_HazardW", (bx, by - hy_out, hz_z), (sx - 0.28, 0.006, 0.072), pal["hazard"], rot=(taper_ay, 0, 0), box_uv=True))

    # Interior dark anti-slip rubber mat
    objs.append(_box("Bucket_FloorMat", (bx, by, z0 + 0.015), (sx - 0.20, sy - 0.20, 0.018), pal["rubber"], bevel=0.006))

    # Side auxiliary control console (on +Y outside lip) + red E-stop mushroom + joystick boot
    cx, cy, cz = bx + 0.24, by + 0.56 * sy + 0.055, z_top - 0.06
    objs.append(_box("Bucket_ControlBox", (cx, cy, cz), (0.24, 0.12, 0.13), pal["dark_steel"], rot=(0.25, 0, 0), bevel=0.012))
    objs.append(_cyl("Bucket_EStop", (cx + 0.06, cy + 0.02, cz + 0.075), 0.020, 0.022, 0.022, pal["estop_red"], segs=18, rot=(0.25, 0, 0), bevel=0.004))
    objs.append(_cyl("Bucket_Joystick", (cx - 0.05, cy + 0.015, cz + 0.088), 0.016, 0.010, 0.058, pal["rubber_gloss"], segs=16, rot=(0.25, 0, 0), bevel=0.003))

    # Exterior steel leveling yoke + chrome tilt cylinder beneath +X side of bucket
    objs.append(_box("Bucket_LevelYoke", (bx + 0.52 * sx + 0.06, by, z0 + 0.14), (0.24, 0.34, 0.28), pal["dark_steel"], bevel=0.018))
    objs.append(_seg_cyl("Bucket_TiltCyl", (bx + 0.36, by + 0.16, z0 - 0.18), (bx + 0.42, by + 0.16, z0 + 0.38), 0.036, pal["dark_steel"], segs=16))
    objs.append(_seg_cyl("Bucket_TiltRod", (bx + 0.42, by + 0.16, z0 + 0.34), (bx + 0.44, by + 0.16, z0 + 0.52), 0.022, pal["chrome"], segs=16))

    # Precision bolted UR10e riser pedestal (top face EXACTLY at ROBOT_BASE_POS[2])
    rx, ry, rz = ROBOT_BASE_POS
    ped_bot = z0 + 0.02
    ped_h = rz - ped_bot
    objs.append(_cyl("Pedestal_BasePlate", (rx, ry, ped_bot + 0.018), 0.19, 0.19, 0.036, pal["dark_steel"], segs=28, bevel=0.005))
    objs.append(_cyl("Pedestal_Column", (rx, ry, ped_bot + 0.5 * ped_h), 0.105, 0.092, ped_h - 0.032, pal["galv"], segs=28))
    objs.append(_cyl("Pedestal_TopFlange", (rx, ry, rz - 0.018), 0.132, 0.132, 0.036, pal["dark_steel"], segs=28, bevel=0.005))
    for k in range(4):
        ang = k * (math.pi / 2.0) + math.pi / 4.0
        gus_xz = [(0.098, 0.0), (0.180, 0.0), (0.098, 0.22)]
        g = _extrude_profile_y(f"Pedestal_Gusset_{k}", gus_xz, 0.014, (rx, ry, ped_bot + 0.034), pal["dark_steel"], bevel=0.002)
        g.rotation_euler = Euler((0, 0, ang), "XYZ")
        objs.append(g)
        objs.append(_cyl(f"Pedestal_AnchorBolt_{k}", (rx + 0.155 * math.cos(ang + 0.4), ry + 0.155 * math.sin(ang + 0.4), ped_bot + 0.044), 0.011, 0.011, 0.016, pal["chrome"], segs=6))
    for k in range(6):
        a = 2.0 * math.pi * k / 6.0
        objs.append(_cyl(f"Pedestal_FlangeBolt_{k}", (rx + 0.110 * math.cos(a), ry + 0.110 * math.sin(a), rz - 0.040), 0.0085, 0.0085, 0.014, pal["chrome"], segs=6))
    # Flexible power/5G conduit running up the +Y side of pedestal
    cond_pts = [(rx + 0.09, ry + 0.16, ped_bot + 0.06), (rx + 0.06, ry + 0.135, ped_bot + 0.55), (rx + 0.04, ry + 0.125, ped_bot + 1.05), (rx + 0.02, ry + 0.105, rz - 0.08)]
    objs.append(_curve_tube("Pedestal_Conduit", cond_pts, 0.018, pal["rubber_gloss"], res=8, bevel_res=4))
    return objs


def _build_wheel(name: str, center, radius: float, width: float, pal: Dict[str, bpy.types.Material], flip_outer: float = 1.0) -> List[bpy.types.Object]:
    """Rounded rubber heavy-duty utility tire with radial tread lugs, concave rim & 8 hex lug nuts (axle = Y)."""
    objs: List[bpy.types.Object] = []
    cx, cy, cz = center
    rot_y = (math.pi / 2, 0, 0)
    # Tire carcass + rounded shoulders
    objs.append(_cyl(f"{name}_Tire", center, radius, radius, width, pal["rubber"], segs=32, rot=rot_y, bevel=0.055))
    # Proud silver steel wheel rim + recessed brake-drum dish + raised axle hub
    objs.append(_cyl(f"{name}_Rim", (cx, cy + flip_outer * 0.006, cz), radius * 0.58, radius * 0.58, width * 1.03, pal["rim_silver"], segs=28, rot=rot_y, bevel=0.016))
    objs.append(_cyl(f"{name}_RimDish", (cx, cy + flip_outer * 0.010, cz), radius * 0.44, radius * 0.44, width * 1.045, pal["galv"], segs=24, rot=rot_y, bevel=0.010))
    objs.append(_cyl(f"{name}_Hub", (cx, cy + flip_outer * (0.52 * width + 0.01), cz), radius * 0.21, radius * 0.17, 0.07, pal["dark_steel"], segs=20, rot=rot_y, bevel=0.012))
    # 8 hex lug nuts on outer face
    for k in range(8):
        a = 2.0 * math.pi * k / 8.0
        lx = cx + radius * 0.32 * math.cos(a)
        lz = cz + radius * 0.32 * math.sin(a)
        objs.append(_cyl(f"{name}_Lug_{k}", (lx, cy + flip_outer * (0.53 * width + 0.008), lz), 0.016, 0.016, 0.024, pal["chrome"], segs=6, rot=rot_y))
    # 24 radial tread blocks around circumference
    for k in range(24):
        a = 2.0 * math.pi * k / 24.0
        tx = cx + (radius - 0.002) * math.cos(a)
        tz = cz + (radius - 0.002) * math.sin(a)
        objs.append(_box(f"{name}_Tread_{k}", (tx, cy, tz), (0.018, width * 0.72, 0.052), pal["rubber"], rot=(0, -a, 0), bevel=0.004, segs=1))
    return objs


def _build_traffic_cone(name: str, x: float, y: float, pal: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    z0 = ROAD_TOP_Z
    return [
        _box(f"{name}_Base", (x, y, z0 + 0.022), (0.36, 0.36, 0.044), pal["rubber"], bevel=0.012),
        _cyl(f"{name}_Body", (x, y, z0 + 0.38), 0.14, 0.026, 0.68, pal["cone_orange"], segs=20, bevel=0.006),
        _cyl(f"{name}_StripeA", (x, y, z0 + 0.52), 0.095, 0.072, 0.11, pal["refl_white"], segs=20),
        _cyl(f"{name}_StripeB", (x, y, z0 + 0.32), 0.125, 0.110, 0.08, pal["refl_white"], segs=20),
    ]


def _build_bucket_truck(pal: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    """Sculpted cab-over EVN-style 6-wheel aerial bucket truck + box boom + 4 outriggers + cones."""
    objs: List[bpy.types.Object] = []
    bx, by = BUCKET_CENTER_XY
    tx, ty = bx + 2.95, by + 0.85  # (4.67, 2.60) — centered cleanly in near asphalt lane
    z0 = ROAD_TOP_Z
    r_wheel = 0.44
    wz = z0 + r_wheel  # 0.468 m

    # 1. Steel ladder chassis rails + underbody fuel tank + exhaust muffler
    for k, sy in enumerate((-0.44, 0.44)):
        objs.append(_box(f"Truck_ChassisRail_{k}", (tx + 0.35, ty + sy, 0.56), (5.55, 0.12, 0.20), pal["dark_steel"], bevel=0.012))
    objs.append(_box("Truck_FuelTank", (tx + 0.95, ty - 0.86, 0.50), (0.78, 0.40, 0.36), pal["galv"], bevel=0.04, segs=3))

    # 2. Sculpted cab-over utility cab (Isuzu N-Series proportions, sloped aerodynamic windshield & beveled corners)
    cab_xz = [
        (1.52, 0.62), (3.18, 0.62), (3.30, 0.78), (3.26, 1.38),
        (2.96, 2.38), (2.78, 2.48), (1.58, 2.48), (1.52, 2.38),
    ]
    objs.append(_extrude_profile_y("Truck_CabShell", cab_xz, 2.08, (tx, ty, 0.0), pal["truck_white"], bevel=0.09, segs=4))
    # Lower royal-blue EVN accent panel across cab front & sides
    objs.append(_box("Truck_CabStripe", (tx + 2.38, ty, 1.12), (1.68, 2.10, 0.20), pal["truck_blue"], bevel=0.015))
    # Sloped tinted front windshield (matches slope from (3.26, 1.38) -> (2.96, 2.38), ~16.7 deg tilt)
    ws_ang = -math.atan2(3.26 - 2.96, 2.38 - 1.38)
    objs.append(_box("Truck_WindshieldFrame", (tx + 3.10, ty, 1.89), (0.04, 1.82, 0.82), pal["rubber_gloss"], rot=(0, ws_ang, 0), bevel=0.015))
    objs.append(_box("Truck_WindshieldGlass", (tx + 3.115, ty, 1.89), (0.025, 1.72, 0.74), pal["cab_glass"], rot=(0, ws_ang, 0), bevel=0.010))
    # Twin windshield wipers sitting cleanly in front of the sloped glass
    for k, wy in enumerate((-0.42, 0.22)):
        objs.append(_box(f"Truck_Wiper_{k}", (tx + 3.225, ty + wy + 0.14, 1.56), (0.014, 0.54, 0.020), pal["rubber_gloss"], rot=(0.14, ws_ang, 0)))
    # Sloped side door windows, dark B-pillars, recessed door seams & handles, dual bracket mirrors
    side_win_xz = [(1.76, 1.48), (3.08, 1.48), (2.86, 2.24), (1.76, 2.24)]
    objs.append(_extrude_profile_y("Truck_SideWindows", side_win_xz, 2.11, (tx, ty, 0.0), pal["cab_glass"], bevel=0.014, segs=2))
    for k, side in enumerate((-1.0, 1.0)):
        objs.append(_box(f"Truck_DoorSeamF_{k}", (tx + 2.98, ty + side * 1.045, 1.08), (0.018, 0.012, 0.78), pal["rubber_gloss"]))
        objs.append(_box(f"Truck_DoorSeamR_{k}", (tx + 1.66, ty + side * 1.045, 1.48), (0.018, 0.012, 1.62), pal["rubber_gloss"]))
        objs.append(_box(f"Truck_DoorHandle_{k}", (tx + 1.82, ty + side * 1.055, 1.32), (0.14, 0.025, 0.038), pal["dark_steel"], bevel=0.008))
        objs.append(_box(f"Truck_CabStep_{k}", (tx + 2.38, ty + side * 1.02, 0.44), (0.48, 0.14, 0.06), pal["dark_steel"], bevel=0.01))
        # Dual tubular mirror arm + main mirror + convex spot mirror
        objs.append(_seg_cyl(f"Truck_MirrorArmT_{k}", (tx + 2.86, ty + side * 1.04, 2.16), (tx + 2.94, ty + side * 1.24, 2.14), 0.010, pal["dark_steel"], segs=10))
        objs.append(_seg_cyl(f"Truck_MirrorArmB_{k}", (tx + 2.98, ty + side * 1.04, 1.60), (tx + 2.94, ty + side * 1.24, 1.68), 0.010, pal["dark_steel"], segs=10))
        objs.append(_box(f"Truck_MirrorMain_{k}", (tx + 2.94, ty + side * 1.24, 1.96), (0.075, 0.16, 0.34), pal["dark_steel"], bevel=0.018))
        objs.append(_cyl(f"Truck_MirrorSpot_{k}", (tx + 2.94, ty + side * 1.24, 1.72), 0.072, 0.072, 0.045, pal["dark_steel"], segs=18, rot=(0, math.pi / 2, 0), bevel=0.01))
        # Molded front wheel arch fender
        objs.append(_box(f"Truck_FenderF_{k}", (tx + 2.26, ty + side * 1.06, 0.94), (0.98, 0.12, 0.10), pal["rubber_gloss"], bevel=0.025))
    # Contoured front grille (4 chrome slats), dual headlights, amber turn signals, front bumper, license plate
    objs.append(_box("Truck_GrilleRecess", (tx + 3.27, ty, 1.12), (0.04, 1.26, 0.36), pal["rubber_gloss"], bevel=0.016))
    for k in range(4):
        objs.append(_box(f"Truck_GrilleSlat_{k}", (tx + 3.295, ty, 1.00 + k * 0.08), (0.02, 1.18, 0.024), pal["chrome"], bevel=0.005))
    for k, side in enumerate((-1.0, 1.0)):
        objs.append(_box(f"Truck_Headlight_{k}", (tx + 3.27, ty + side * 0.80, 1.04), (0.045, 0.24, 0.14), pal["headlight"], bevel=0.014))
        objs.append(_box(f"Truck_TurnSig_{k}", (tx + 3.26, ty + side * 0.86, 1.18), (0.04, 0.16, 0.08), pal["amber_led"], bevel=0.012))
    objs.append(_box("Truck_FrontBumper", (tx + 3.30, ty, 0.60), (0.22, 2.20, 0.28), pal["dark_steel"], bevel=0.045, segs=3))
    objs.append(_box("Truck_FrontHazard", (tx + 3.415, ty, 0.60), (0.008, 1.88, 0.11), pal["hazard"], box_uv=True))
    objs.append(_box("Truck_LicensePlate", (tx + 3.42, ty, 0.56), (0.01, 0.42, 0.11), pal["refl_white"], bevel=0.004))
    # Rooftop low-profile amber LED lightbar + twin mounts
    objs.append(_box("Truck_LightbarBody", (tx + 2.28, ty, 2.58), (0.24, 1.18, 0.095), pal["amber_led"], bevel=0.032, segs=3))
    objs.append(_box("Truck_LightbarMid", (tx + 2.28, ty, 2.58), (0.25, 0.30, 0.10), pal["truck_white"], bevel=0.015))
    for k, sy in enumerate((-0.44, 0.44)):
        objs.append(_box(f"Truck_LightbarFoot_{k}", (tx + 2.28, ty + sy, 2.51), (0.12, 0.08, 0.07), pal["dark_steel"], bevel=0.008))

    # 3. EVN-style beveled white/blue utility service body + recessed tool lockers + rear ladder + taillights
    objs.append(_box("Truck_ServiceBody", (tx - 0.40, ty, 1.06), (3.78, 2.22, 0.88), pal["truck_white"], bevel=0.045, segs=3))
    objs.append(_box("Truck_BodyStripe", (tx - 0.40, ty, 0.72), (3.81, 2.24, 0.19), pal["truck_blue"], bevel=0.012))
    objs.append(_box("Truck_DeckTop", (tx - 0.40, ty, 1.50), (3.74, 2.16, 0.04), pal["dark_steel"], bevel=0.010))
    # Cab-guard headache rack behind cab
    for k, sy in enumerate((-0.92, 0.92)):
        objs.append(_seg_cyl(f"Truck_RackPost_{k}", (tx + 1.40, ty + sy, 1.50), (tx + 1.40, ty + sy, 2.48), 0.028, pal["dark_steel"], segs=12))
    for k, zr in enumerate((1.88, 2.18, 2.46)):
        objs.append(_seg_cyl(f"Truck_RackBar_{k}", (tx + 1.40, ty - 0.92, zr), (tx + 1.40, ty + 0.92, zr), 0.022, pal["dark_steel"], segs=10))
    # 4 recessed tool-locker compartment doors per side with chrome T-handle latches & hinges
    for k, side in enumerate((-1.0, 1.0)):
        objs.append(_box(f"Truck_FenderR_{k}", (tx - 1.25, ty + side * 1.12, 0.98), (1.10, 0.14, 0.10), pal["rubber_gloss"], bevel=0.025))
        objs.append(_box(f"Truck_Mudflap_{k}", (tx - 1.82, ty + side * 0.98, 0.34), (0.025, 0.56, 0.36), pal["rubber"], bevel=0.004))
        for j, lx in enumerate((tx - 1.92, tx - 0.42, tx + 0.42, tx + 1.14)):
            dw = 0.58 if j == 0 else 0.72
            objs.append(_box(f"Truck_LockerFrame_{k}_{j}", (lx, ty + side * 1.11, 1.14), (dw, 0.018, 0.56), pal["dark_steel"], bevel=0.006))
            objs.append(_box(f"Truck_LockerDoor_{k}_{j}", (lx, ty + side * 1.116, 1.14), (dw - 0.05, 0.016, 0.50), pal["truck_white"], bevel=0.008))
            objs.append(_box(f"Truck_LockerLatch_{k}_{j}", (lx, ty + side * 1.132, 1.28), (0.11, 0.022, 0.045), pal["chrome"], bevel=0.006))
    # Rear step bumper + triple taillight clusters + rear hazard band + access grab handles
    objs.append(_box("Truck_RearBumper", (tx - 2.34, ty, 0.54), (0.24, 2.24, 0.24), pal["dark_steel"], bevel=0.035, segs=3))
    objs.append(_box("Truck_RearHazard", (tx - 2.465, ty, 0.54), (0.008, 2.04, 0.12), pal["hazard"], box_uv=True))
    for k, side in enumerate((-1.0, 1.0)):
        objs.append(_box(f"Truck_TailHousing_{k}", (tx - 2.30, ty + side * 0.84, 0.88), (0.04, 0.42, 0.15), pal["rubber_gloss"], bevel=0.012))
        objs.append(_box(f"Truck_TailRed_{k}", (tx - 2.32, ty + side * 0.90, 0.88), (0.02, 0.16, 0.10), pal["taillight"], bevel=0.006))
        objs.append(_box(f"Truck_TailAmb_{k}", (tx - 2.32, ty + side * 0.72, 0.88), (0.02, 0.12, 0.10), pal["amber_led"], bevel=0.006))
        objs.append(_seg_cyl(f"Truck_RearGrab_{k}", (tx - 2.33, ty + side * 1.02, 0.82), (tx - 2.33, ty + side * 1.02, 1.44), 0.016, pal["safety_yellow"], segs=12))

    # 4. 6 heavy wheels (single front, dual rear!)
    objs.extend(_build_wheel("Wheel_FL", (tx + 2.26, ty - 0.98, wz), r_wheel, 0.26, pal, flip_outer=-1.0))
    objs.extend(_build_wheel("Wheel_FR", (tx + 2.26, ty + 0.98, wz), r_wheel, 0.26, pal, flip_outer=1.0))
    for k, (wy, fl) in enumerate(((ty - 0.80, -1.0), (ty - 1.07, -1.0), (ty + 0.80, 1.0), (ty + 1.07, 1.0))):
        objs.extend(_build_wheel(f"Wheel_R{k}", (tx - 1.25, wy, wz), r_wheel, 0.24, pal, flip_outer=fl))
    # Yellow wheel chocks
    for k, cx_off in enumerate((1.72, 2.80)):
        objs.append(_box(f"Truck_Chock_{k}", (tx + cx_off, ty + 0.98, z0 + 0.065), (0.16, 0.20, 0.13), pal["safety_yellow"], bevel=0.015))

    # 5. Box-section telescoping insulated aerial boom + slewing turret + hydraulic cylinder + curved hoses
    p_turret_base = (bx + 2.35, by + 0.85, 1.50)
    p_turret_pin = (bx + 2.35, by + 0.85, 2.22)
    p_mid_boom = (bx + 1.38, by + 0.44, 4.78)
    p_bucket_mt = (bx + 0.35, by + 0.00, BUCKET_FLOOR_Z + 0.08)
    objs.append(_cyl("Boom_Pedestal", (p_turret_base[0], p_turret_base[1], 1.76), 0.44, 0.38, 0.52, pal["dark_steel"], segs=28, bevel=0.02))
    objs.append(_cyl("Boom_SlewRing", (p_turret_base[0], p_turret_base[1], 2.04), 0.46, 0.46, 0.08, pal["galv"], segs=28, bevel=0.01))
    objs.append(_box("Boom_TurretYoke", (p_turret_base[0], p_turret_base[1], 2.26), (0.58, 0.46, 0.38), pal["truck_white"], bevel=0.035, segs=3))
    objs.append(_cyl("Boom_PivotPin", p_turret_pin, 0.055, 0.055, 0.52, pal["chrome"], segs=18, rot=(math.pi / 2, 0, 0), bevel=0.008))
    # Beveled rectangular lower steel boom + collar + insulated upper orange fiberglass boom
    objs.append(_seg_beam("Boom_LowerSteel", p_turret_pin, p_mid_boom, (0.30, 0.24), pal["truck_white"], bevel=0.024))
    objs.append(_seg_beam("Boom_Collar", (p_mid_boom[0] + 0.06, p_mid_boom[1] + 0.03, p_mid_boom[2] - 0.16),
                          (p_mid_boom[0] - 0.06, p_mid_boom[1] - 0.03, p_mid_boom[2] + 0.16), (0.34, 0.28), pal["dark_steel"], bevel=0.020))
    objs.append(_seg_beam("Boom_UpperFRP", p_mid_boom, p_bucket_mt, (0.21, 0.17), pal["frp_orange"], bevel=0.020))
    # Dielectric yellow stripe near upper end of fiberglass boom
    p_s0 = Vector(p_mid_boom).lerp(Vector(p_bucket_mt), 0.72)
    p_s1 = Vector(p_mid_boom).lerp(Vector(p_bucket_mt), 0.78)
    objs.append(_seg_beam("Boom_DielectricBand", p_s0, p_s1, (0.22, 0.18), pal["safety_yellow"], bevel=0.010))
    # Heavy hydraulic lift cylinder (dark barrel + gleaming chrome rod) + side leveling rod
    p_c0 = (p_turret_base[0] - 0.26, p_turret_base[1] - 0.08, 1.88)
    p_c_mid = Vector(p_c0).lerp(Vector(p_mid_boom) + Vector((-0.10, -0.05, -0.55)), 0.56)
    p_c1 = tuple(Vector(p_mid_boom) + Vector((-0.10, -0.05, -0.55)))
    objs.append(_seg_cyl("Boom_LiftBarrel", p_c0, p_c_mid, 0.072, pal["dark_steel"], segs=20))
    objs.append(_seg_cyl("Boom_LiftRod", p_c_mid, p_c1, 0.044, pal["chrome"], segs=18))
    objs.append(_seg_cyl("Boom_LevelRod", (p_turret_pin[0], p_turret_pin[1] + 0.19, p_turret_pin[2] + 0.05),
                         (p_bucket_mt[0] + 0.05, p_bucket_mt[1] + 0.15, p_bucket_mt[2] + 0.05), 0.016, pal["galv"], segs=12))
    # 2 looping flexible black hydraulic hoses along the turret & lower boom
    for k, dy in enumerate((-0.16, -0.20)):
        hose = [
            (p_turret_base[0] + 0.18, p_turret_base[1] + dy, 1.95),
            (p_turret_base[0] + 0.34, p_turret_base[1] + dy - 0.08, 2.55),
            (p_turret_base[0] - 0.15, p_turret_base[1] + dy - 0.04, 3.15),
            (p_mid_boom[0] + 0.08, p_mid_boom[1] + dy * 0.6, p_mid_boom[2] - 0.25),
        ]
        objs.append(_curve_tube(f"Boom_HydHose_{k}", hose, 0.015, pal["rubber_gloss"], res=8, bevel_res=3))

    # 6. 4 extended out-and-down hydraulic outriggers (clear of rear tires at tx-1.25 and inside asphalt y=0.62..7.82)
    for k, ox in enumerate((tx - 2.02, tx + 0.85)):
        objs.append(_box(f"Outrigger_Housing_{k}", (ox, ty, 0.56), (0.24, 2.26, 0.24), pal["dark_steel"], bevel=0.02))
        for j, side in enumerate((-1.0, 1.0)):
            objs.append(_box(f"Outrigger_Beam_{k}_{j}", (ox, ty + side * 1.44, 0.56), (0.18, 0.88, 0.18), pal["hazard"], bevel=0.015, box_uv=True))
            objs.append(_cyl(f"Outrigger_Jack_{k}_{j}", (ox, ty + side * 1.78, 0.44), 0.068, 0.068, 0.42, pal["dark_steel"], segs=18, bevel=0.008))
            objs.append(_cyl(f"Outrigger_Rod_{k}_{j}", (ox, ty + side * 1.78, 0.16), 0.044, 0.044, 0.24, pal["chrome"], segs=16))
            objs.append(_box(f"Outrigger_Pad_{k}_{j}", (ox, ty + side * 1.78, z0 + 0.028), (0.48, 0.48, 0.056), pal["frp_orange"], bevel=0.014))

    # 7. 4 bright reflective traffic safety cones around the work truck
    for k, (cx, cy) in enumerate(((tx - 2.95, ty - 1.15), (tx - 2.95, ty + 1.95), (tx + 3.95, ty - 1.10), (tx + 3.95, ty + 1.95))):
        objs.extend(_build_traffic_cone(f"TrafficCone_{k}", cx, cy, pal))

    return objs


def _render_preview(preview_dir: str, name: str, eye, target, lens_mm: float = 32.0, res=(800, 560), samples: int = 20) -> None:
    os.makedirs(preview_dir, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    if not scene.world:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.42, 0.56, 0.74, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    if "PreviewSun" not in bpy.data.objects:
        ldata = bpy.data.lights.new("PreviewSun", "SUN")
        ldata.energy = 3.2
        ldata.angle = math.radians(2.0)
        lobj = bpy.data.objects.new("PreviewSun", ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.rotation_euler = Euler((math.radians(48), math.radians(-18), math.radians(-35)), "XYZ")

    cdata = bpy.data.cameras.get("PreviewCam") or bpy.data.cameras.new("PreviewCam")
    cdata.lens = lens_mm
    cdata.clip_start = 0.01
    cdata.clip_end = 500.0
    cobj = bpy.data.objects.get("PreviewCam")
    if cobj is None:
        cobj = bpy.data.objects.new("PreviewCam", cdata)
        bpy.context.collection.objects.link(cobj)
    cobj.location = Vector(eye)
    direction = Vector(target) - Vector(eye)
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cobj
    out_path = os.path.join(preview_dir, name)
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"[Preview] Saved {out_path}")


def main() -> None:
    args = _parse_args()
    os.makedirs(args.out, exist_ok=True)
    _clear_scene()
    pal = _build_palette()

    # 1. Hotline clamp
    clamp_objs = _build_hotline_clamp(pal)
    _export_selected(clamp_objs, os.path.join(args.out, "hotline_clamp.usdc"))

    # 2. FCO fuse tube
    fco_objs = _build_fco_fuse_tube(pal)
    _export_selected(fco_objs, os.path.join(args.out, "fco_fuse_tube_c.usdc"))

    # 3. FCO upper hood hardware
    hood_objs = _build_fco_hood_hardware(pal)
    _export_selected(hood_objs, os.path.join(args.out, "fco_hood_hardware.usdc"))

    if args.preview:
        # Arrange the 3 small hardware parts side-by-side temporarily for studio close-up preview
        for o in fco_objs:
            o.location.x += 0.28
        for o in hood_objs:
            o.location.x += 0.28
            o.location.z += FCO_TUBE_LEN_M
        _render_preview(args.preview, "preview_clamp_fco.png", (0.72, -0.92, 0.26), (0.14, 0.0, 0.16), lens_mm=38.0)

    # Clear & build large world-anchored assemblies (bucket + truck)
    _clear_scene()
    pal = _build_palette()
    bucket_objs = _build_frp_bucket_and_pedestal(pal)
    _export_selected(bucket_objs, os.path.join(args.out, "frp_bucket_pedestal.usdc"))

    truck_objs = _build_bucket_truck(pal)
    _export_selected(truck_objs, os.path.join(args.out, "bucket_truck.usdc"))

    if args.preview:
        # Add simple dark ground plane for studio contact shadows
        _box("PreviewGround", (4.0, 2.5, ROAD_TOP_Z - 0.02), (40.0, 40.0, 0.04), pal["rubber_gloss"])
        bx, by = BUCKET_CENTER_XY
        tx, ty = bx + 2.95, by + 0.85
        _render_preview(args.preview, "preview_bucket.png", (bx + 2.2, by - 2.2, BUCKET_FLOOR_Z + 1.55), (bx, by, BUCKET_FLOOR_Z + 0.72), lens_mm=34.0)
        _render_preview(args.preview, "preview_truck_front.png", (tx + 7.2, ty + 5.6, 2.55), (tx + 1.0, ty, 1.35), lens_mm=34.0)
        _render_preview(args.preview, "preview_truck_34.png", (-5.2, 14.5, 2.4), (2.8, 1.8, 4.4), lens_mm=22.0)


if __name__ == "__main__":
    main()
