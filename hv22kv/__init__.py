"""HV22kV Live-Line Maintenance Robot Co-Simulation Package.

Combines:
- 1:1 EVN 22 kV 3-phase distribution pole geometry (QCVN 25:2025/BCT)
- 3D electrostatic field solver (CSM 3D; optional Elmer FEM export)
- Real-time 3-phase 22 kV feeder/fault/arc circuit solver (optional OpenModelica export)
- 5G NR / 4G LTE bidirectional link with FIFO video stream & EMI coupling (optional Sionna bridge)
- UR10e + 0.82 m IEC 60855-1 FRP hot-stick kinematics, outer-shell CBF & rule-based FSM shared autonomy
- NVIDIA Isaac Lab v3.0.0 GA replay & RL environment scaffolding
"""

__version__ = "0.1.0"
