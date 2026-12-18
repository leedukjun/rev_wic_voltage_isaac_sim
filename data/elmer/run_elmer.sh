#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gmsh -2 pole_22kv_2d.geo -o pole_22kv_2d.msh
ElmerGrid 14 2 pole_22kv_2d.msh -autoclean -out mesh
ElmerSolver case_real.sif
ElmerSolver case_imag.sif
echo '>>> Elmer FEM finished! Outputs: mesh/field_real_t0001.vtu, mesh/field_imag_t0001.vtu'
