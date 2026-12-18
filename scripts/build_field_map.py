#!/usr/bin/env python3
"""Solve 3D 22 kV electric field (CSM), export Elmer FEM project, and plot contour maps."""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import (
    CONDUCTOR_YZ,
    FIELD_GRID_MAX,
    FIELD_GRID_MIN,
    FIELD_GRID_SHAPE,
    FIELD_MAP_PATH,
    MAD_QCVN_22KV_M,
    MAIN_XARM_LEN_Y,
    MAIN_XARM_Z,
    OUTPUTS_DIR,
    PHASE_COLORS_RGB,
    PHASE_NAMES,
    POLE_HEIGHT_M,
    ROBOT_BASE_POS,
    TOOL_AXIS_CLAMP,
    TOOL_LENGTH_M,
    CLAMP_TARGET_POS,
)
from hv22kv.electrical.electric_field import (
    CSM3DElectricFieldSolver,
    FieldMap3D,
    breakdown_strength_kv_m,
    peek_corona_onset_kv_m,
)
from hv22kv.electrical.elmer_fem import export_elmer_project, import_elmer_2d_vtu_to_field_map


def main() -> None:
    os.makedirs(os.path.dirname(FIELD_MAP_PATH), exist_ok=True)
    plots_dir = os.path.join(OUTPUTS_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Export Gmsh + Elmer FEM files (for 2D/3D FEM cross-verification when gmsh/elmer is installed)
    geo, sif_re, sif_im = export_elmer_project()
    print(f"[Elmer] Exported {geo}, {sif_re}, {sif_im}")

    vtu_re = os.path.join(os.path.dirname(geo), "mesh", "field_real_t0001.vtu")
    vtu_im = os.path.join(os.path.dirname(geo), "mesh", "field_imag_t0001.vtu")
    if os.path.isfile(vtu_re) and os.path.isfile(vtu_im):
        print("[Elmer] Found VTU outputs -> importing Elmer FEM field map...")
        fmap = import_elmer_2d_vtu_to_field_map(vtu_re, vtu_im, FIELD_GRID_MIN, FIELD_GRID_MAX, FIELD_GRID_SHAPE)
    else:
        print("[CSM] Solving 3D 22 kV Charge Simulation Method (3 phases + grounded pole/crossarms)...")
        solver = CSM3DElectricFieldSolver(include_grounded_structure=True)
        print(f"[CSM] Boundary RMS error = {solver.boundary_rms_error_v:.1f} V (vs 12,702 V phase RMS)")
        print(f"[CSM] Peek corona onset  = {peek_corona_onset_kv_m():.1f} kV/m RMS")
        print(f"[CSM] Air breakdown      = {breakdown_strength_kv_m():.1f} kV/m RMS (32 C, 75% RH)")
        fmap = solver.build_field_map(FIELD_GRID_MIN, FIELD_GRID_MAX, FIELD_GRID_SHAPE)

    fmap.save(FIELD_MAP_PATH)
    print(f"[FieldMap] Saved {FIELD_MAP_PATH} ({os.path.getsize(FIELD_MAP_PATH):,} bytes), shape={fmap.e_rms_kv_m.shape}")

    # Quick sanity check of E_rms at the UR10e wrist while clamping Phase C
    ax = np.array(TOOL_AXIS_CLAMP)
    ax /= np.linalg.norm(ax)
    wrist_clamp = np.array(CLAMP_TARGET_POS) - TOOL_LENGTH_M * ax
    print(f"[Probe] E_rms at robot base  = {fmap.query_e_rms(np.array(ROBOT_BASE_POS)):.2f} kV/m")
    print(f"[Probe] E_rms at wrist clamp = {fmap.query_e_rms(wrist_clamp):.2f} kV/m (V = {fmap.query_v_rms(wrist_clamp):.2f} kV)")

    # 2. Plot YZ cross-section at x = 0.95 m (Phase C hotline clamp plane)
    ys = np.linspace(FIELD_GRID_MIN[1], FIELD_GRID_MAX[1], 140)
    zs = np.linspace(FIELD_GRID_MIN[2], FIELD_GRID_MAX[2], 140)
    yy, zz = np.meshgrid(ys, zs, indexing="xy")
    pts = np.stack([np.full_like(yy, CLAMP_TARGET_POS[0]), yy, zz], axis=-1).reshape(-1, 3)
    e_grid = np.clip(fmap.query_e_rms(pts).reshape(yy.shape), 0.1, 400.0)
    v_grid = fmap.query_v_rms(pts).reshape(yy.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=140)
    cf0 = axes[0].contourf(yy, zz, np.log10(e_grid), levels=np.linspace(-0.5, 2.5, 31), cmap="inferno", extend="both")
    cb0 = fig.colorbar(cf0, ax=axes[0], label="E_rms [kV/m] (log scale)")
    cb0.set_ticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cb0.set_ticklabels(["0.3", "1", "3.2", "10", "32", "100", "316"])
    axes[0].set_title(f"22 kV Electric Field E_rms (YZ cross-section, x={CLAMP_TARGET_POS[0]:.2f} m)")

    cf1 = axes[1].contourf(yy, zz, v_grid, levels=24, cmap="viridis")
    fig.colorbar(cf1, ax=axes[1], label="Electric Potential V_rms [kV]")
    axes[1].set_title(f"22 kV Spatial Potential V_rms ({fmap.source})")

    theta = np.linspace(0, 2 * np.pi, 100)
    for ax_p in axes:
        for ph in PHASE_NAMES:
            cy, cz = CONDUCTOR_YZ[ph]
            ax_p.plot(cy, cz, "o", color=PHASE_COLORS_RGB[ph], markersize=8, markeredgecolor="white", label=f"Phase {ph}" if ax_p is axes[0] else None)
            ax_p.plot(cy + MAD_QCVN_22KV_M * np.cos(theta), cz + MAD_QCVN_22KV_M * np.sin(theta), "--", color="cyan", linewidth=1.0, alpha=0.8)
        ax_p.plot([-0.5 * MAIN_XARM_LEN_Y, 0.5 * MAIN_XARM_LEN_Y], [MAIN_XARM_Z, MAIN_XARM_Z], "-", color="lightgrey", linewidth=3)
        ax_p.plot([0, 0], [FIELD_GRID_MIN[2], POLE_HEIGHT_M], "-", color="lightgrey", linewidth=4)
        ax_p.plot(ROBOT_BASE_POS[1], ROBOT_BASE_POS[2], "s", color="lime", markersize=8, label="UR10e Base" if ax_p is axes[0] else None)
        ax_p.plot([wrist_clamp[1], CLAMP_TARGET_POS[1]], [wrist_clamp[2], CLAMP_TARGET_POS[2]], "-", color="yellow", linewidth=2.5, label=f"FRP Hotstick {TOOL_LENGTH_M:.2f} m" if ax_p is axes[0] else None)
        ax_p.set_xlabel("Y (m)")
        ax_p.set_ylabel("Z (m)")
        ax_p.set_xlim(FIELD_GRID_MIN[1], FIELD_GRID_MAX[1])
        ax_p.set_ylim(FIELD_GRID_MIN[2], FIELD_GRID_MAX[2])
        ax_p.set_aspect("equal")
        ax_p.grid(True, alpha=0.25)

    axes[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    out_png = os.path.join(plots_dir, "efield_22kv_contours.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[Plot] Saved {out_png}")


if __name__ == "__main__":
    main()
