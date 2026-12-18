"""Generate Gmsh (.geo) and Elmer FEM (.sif) files to solve 2D/3D 22 kV electric fields via FEM.

With `gmsh` and `elmerfem-csc` installed (on Ubuntu or Brev):
    cd data/elmer
    gmsh -2 pole_22kv_2d.geo -o pole_22kv_2d.msh
    ElmerGrid 14 2 pole_22kv_2d.msh -autoclean -out mesh
    ElmerSolver case_real.sif
    ElmerSolver case_imag.sif

Because the 3-phase grid is 120 deg shifted, solve two independent electrostatic problems (real part Re(V)
and imaginary part Im(V)) and combine E_rms = sqrt(|E_re|^2 + |E_im|^2).
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from typing import Tuple

import numpy as np

from hv22kv.constants import (
    CONDUCTOR_RADIUS_M,
    CONDUCTOR_YZ,
    ELMER_DIR,
    MAIN_XARM_LEN_Y,
    MAIN_XARM_SECTION,
    MAIN_XARM_Z,
    PHASE_ANGLES_RAD,
    PHASE_NAMES,
    POLE_HEIGHT_M,
    POLE_R_BASE_M,
    POLE_R_TOP_M,
    V_PHASE_RMS_V,
)
from hv22kv.electrical.electric_field import FieldMap3D


def export_elmer_project(out_dir: str = ELMER_DIR) -> Tuple[str, str, str]:
    """Export 2D YZ cross-section Gmsh file (at x = 0) + 2 Elmer files case_real/imag.sif."""
    os.makedirs(out_dir, exist_ok=True)
    geo_path = os.path.join(out_dir, "pole_22kv_2d.geo")
    sif_re = os.path.join(out_dir, "case_real.sif")
    sif_im = os.path.join(out_dir, "case_imag.sif")
    run_sh = os.path.join(out_dir, "run_elmer.sh")

    ya, za = CONDUCTOR_YZ["A"]
    yb, zb = CONDUCTOR_YZ["B"]
    yc, zc = CONDUCTOR_YZ["C"]
    r = CONDUCTOR_RADIUS_M
    hx = 0.5 * MAIN_XARM_LEN_Y
    hs = 0.5 * MAIN_XARM_SECTION

    geo = f"""// YZ cross-section (x = 0) of 22 kV EVN pole (Gmsh OpenCASCADE kernel)
SetFactory("OpenCASCADE");

// Air domain: y in [-8, 8], z in [0, 18]
Rectangle(1) = {{-8.0, 0.0, 0.0, 16.0, 18.0}};

// 3 ACSR-120/19 conductors (r = {r} m)
Disk(2) = {{{ya:.4f}, {za:.4f}, 0.0, {r:.5f}}};
Disk(3) = {{{yb:.4f}, {zb:.4f}, 0.0, {r:.5f}}};
Disk(4) = {{{yc:.4f}, {zc:.4f}, 0.0, {r:.5f}}};

// Grounded main steel crossarm
Rectangle(5) = {{{-hx:.4f}, {MAIN_XARM_Z - hs:.4f}, 0.0, {MAIN_XARM_LEN_Y:.4f}, {MAIN_XARM_SECTION:.4f}}};

// Tapered BTLT spun-concrete pole body (grounded)
Point(100) = {{{-POLE_R_BASE_M:.4f}, 0.0, 0.0}};
Point(101) = {{{POLE_R_BASE_M:.4f}, 0.0, 0.0}};
Point(102) = {{{POLE_R_TOP_M:.4f}, {POLE_HEIGHT_M:.4f}, 0.0}};
Point(103) = {{{-POLE_R_TOP_M:.4f}, {POLE_HEIGHT_M:.4f}, 0.0}};
Line(100) = {{100, 101}};
Line(101) = {{101, 102}};
Line(102) = {{102, 103}};
Line(103) = {{103, 100}};
Curve Loop(100) = {{100, 101, 102, 103}};
Plane Surface(6) = {{100}};

// Subtract conductors from air domain
BooleanDifference{{ Surface{{1}}; Delete; }}{{ Surface{{2, 3, 4, 5, 6}}; Delete; }}

Physical Surface("Air", 10) = {{1}};
Physical Curve("PhaseA", 1) = {{ Curve In BoundingBox{{{ya - 2*r:.4f}, {za - 2*r:.4f}, -0.1, {ya + 2*r:.4f}, {za + 2*r:.4f}, 0.1}} }};
Physical Curve("PhaseB", 2) = {{ Curve In BoundingBox{{{yb - 2*r:.4f}, {zb - 2*r:.4f}, -0.1, {yb + 2*r:.4f}, {zb + 2*r:.4f}, 0.1}} }};
Physical Curve("PhaseC", 3) = {{ Curve In BoundingBox{{{yc - 2*r:.4f}, {zc - 2*r:.4f}, -0.1, {yc + 2*r:.4f}, {zc + 2*r:.4f}, 0.1}} }};
Physical Curve("Ground", 4) = {{ Curve In BoundingBox{{-8.1, -0.05, -0.1, 8.1, 0.05, 0.1}} }};
Physical Curve("Crossarm", 5) = {{ Curve In BoundingBox{{{-hx - 0.05:.4f}, {MAIN_XARM_Z - hs - 0.05:.4f}, -0.1, {hx + 0.05:.4f}, {MAIN_XARM_Z + hs + 0.05:.4f}, 0.1}} }};
Physical Curve("Pole", 6) = {{ Curve In BoundingBox{{{-POLE_R_BASE_M - 0.05:.4f}, 0.05, -0.1, {POLE_R_BASE_M + 0.05:.4f}, {POLE_HEIGHT_M + 0.05:.4f}, 0.1}} }};

// Mesh refinement near the 3 phase conductors
Field[1] = Distance;
Field[1].CurvesList = {{
  Curve In BoundingBox{{{ya - 2*r:.4f}, {za - 2*r:.4f}, -0.1, {ya + 2*r:.4f}, {za + 2*r:.4f}, 0.1}},
  Curve In BoundingBox{{{yb - 2*r:.4f}, {zb - 2*r:.4f}, -0.1, {yb + 2*r:.4f}, {zb + 2*r:.4f}, 0.1}},
  Curve In BoundingBox{{{yc - 2*r:.4f}, {zc - 2*r:.4f}, -0.1, {yc + 2*r:.4f}, {zc + 2*r:.4f}, 0.1}}
}};
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = 0.004;
Field[2].SizeMax = 0.45;
Field[2].DistMin = 0.03;
Field[2].DistMax = 2.50;
Background Field = 2;
Mesh.MshFileVersion = 2.2;
"""
    with open(geo_path, "w", encoding="utf-8") as f:
        f.write(geo)

    def _make_sif(part: str, out_file: str) -> str:
        vals = {}
        for ph, ang in zip(PHASE_NAMES, PHASE_ANGLES_RAD):
            vals[ph] = V_PHASE_RMS_V * (math.cos(ang) if part == "real" else math.sin(ang))
        return f"""Header
  CHECK KEYWORDS Warn
  Mesh DB "." "mesh"
End

Simulation
  Max Output Level = 3
  Coordinate System = Cartesian 2D
  Simulation Type = Steady State
  Steady State Max Iterations = 1
  Post File = "{out_file}"
  Output File = "{part}.result"
End

Constants
  Permittivity of Vacuum = 8.8541878128e-12
End

Body 1
  Target Bodies(1) = 10
  Name = "Air"
  Equation = 1
  Material = 1
End

Equation 1
  Active Solvers(1) = 1
End

Solver 1
  Equation = Electrostatics
  Procedure = "StatElecSolve" "StatElecSolver"
  Variable = Potential
  Calculate Electric Field = True
  Linear System Solver = Iterative
  Linear System Iterative Method = BiCGStab
  Linear System Max Iterations = 2000
  Linear System Convergence Tolerance = 1.0e-10
  Linear System Preconditioning = ILU1
End

Material 1
  Name = "Air"
  Relative Permittivity = 1.0
End

Boundary Condition 1
  Target Boundaries(1) = 1
  Name = "PhaseA"
  Potential = {vals['A']:.4f}
End

Boundary Condition 2
  Target Boundaries(1) = 2
  Name = "PhaseB"
  Potential = {vals['B']:.4f}
End

Boundary Condition 3
  Target Boundaries(1) = 3
  Name = "PhaseC"
  Potential = {vals['C']:.4f}
End

Boundary Condition 4
  Target Boundaries(3) = 4 5 6
  Name = "Grounded"
  Potential = 0.0
End
"""

    with open(sif_re, "w", encoding="utf-8") as f:
        f.write(_make_sif("real", "field_real.vtu"))
    with open(sif_im, "w", encoding="utf-8") as f:
        f.write(_make_sif("imag", "field_imag.vtu"))

    with open(run_sh, "w", encoding="utf-8") as f:
        f.write(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "cd \"$(dirname \"$0\")\"\n"
            "gmsh -2 pole_22kv_2d.geo -o pole_22kv_2d.msh\n"
            "ElmerGrid 14 2 pole_22kv_2d.msh -autoclean -out mesh\n"
            "ElmerSolver case_real.sif\n"
            "ElmerSolver case_imag.sif\n"
            "echo '>>> Elmer FEM finished! Outputs: mesh/field_real_t0001.vtu, mesh/field_imag_t0001.vtu'\n"
        )
    os.chmod(run_sh, 0o755)
    return geo_path, sif_re, sif_im


def _parse_ascii_vtu_points_and_field(vtu_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse ASCII VTU file exported by Elmer (Points, electric field, potential)."""
    tree = ET.parse(vtu_path)
    root = tree.getroot()
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"Invalid VTU file: {vtu_path}")
    pts_el = piece.find("./Points/DataArray")
    if pts_el is None or pts_el.attrib.get("format") != "ascii":
        raise ValueError("Only ASCII VTU is supported natively; configure Elmer VTU ASCII output.")
    pts = np.fromstring(pts_el.text or "", sep=" ").reshape(-1, 3)

    efield = None
    pot = None
    for da in piece.findall("./PointData/DataArray"):
        name = da.attrib.get("Name", "").lower()
        if "electric field" in name:
            efield = np.fromstring(da.text or "", sep=" ").reshape(-1, 3)
        elif name == "potential":
            pot = np.fromstring(da.text or "", sep=" ")
    if efield is None or pot is None:
        raise ValueError(f"Missing potential/electric field arrays in {vtu_path}")
    return pts, efield, pot


def import_elmer_2d_vtu_to_field_map(
    vtu_real: str,
    vtu_imag: str,
    grid_min: Tuple[float, float, float],
    grid_max: Tuple[float, float, float],
    shape: Tuple[int, int, int],
) -> FieldMap3D:
    """Convert 2D (YZ) Elmer result into FieldMap3D (extruded along X-axis)."""
    pts_r, e_r, v_r = _parse_ascii_vtu_points_and_field(vtu_real)
    _, e_i, v_i = _parse_ascii_vtu_points_and_field(vtu_imag)
    e_rms = np.sqrt(np.sum(e_r ** 2 + e_i ** 2, axis=-1)) * 1e-3
    v_rms = np.sqrt(v_r ** 2 + v_i ** 2) * 1e-3
    yz_nodes = pts_r[:, :2]

    ys = np.linspace(grid_min[1], grid_max[1], shape[1])
    zs = np.linspace(grid_min[2], grid_max[2], shape[2])
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    q = np.stack([yy.ravel(), zz.ravel()], axis=-1)

    # k-nearest IDW interpolation (k=4) without scipy
    e_2d = np.zeros(len(q), dtype=np.float32)
    v_2d = np.zeros(len(q), dtype=np.float32)
    for idx in range(0, len(q), 256):
        sub = q[idx : idx + 256]
        d2 = np.sum((sub[:, None, :] - yz_nodes[None, :, :]) ** 2, axis=-1)
        nn = np.argpartition(d2, 4, axis=1)[:, :4]
        dn2 = np.maximum(np.take_along_axis(d2, nn, axis=1), 1e-10)
        w = 1.0 / dn2
        w /= np.sum(w, axis=1, keepdims=True)
        e_2d[idx : idx + 256] = np.sum(w * e_rms[nn], axis=1)
        v_2d[idx : idx + 256] = np.sum(w * v_rms[nn], axis=1)

    e_slice = e_2d.reshape(shape[1], shape[2])
    v_slice = v_2d.reshape(shape[1], shape[2])
    e_3d = np.broadcast_to(e_slice[None, :, :], shape).astype(np.float32).copy()
    v_3d = np.broadcast_to(v_slice[None, :, :], shape).astype(np.float32).copy()
    return FieldMap3D(
        grid_min=np.array(grid_min, dtype=np.float64),
        grid_max=np.array(grid_max, dtype=np.float64),
        e_rms_kv_m=e_3d,
        v_rms_kv=v_3d,
        source="elmer_fem_2d_extruded",
    )
