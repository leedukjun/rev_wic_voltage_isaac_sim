"""HV22kV Live-Line Maintenance Robot Co-Simulation Package.

Combines:
- 1:1 EVN 22 kV 3-phase distribution pole geometry (QCVN 01:2020/BCT)
- 3D electrostatic field solver (CSM + Elmer FEM pipeline + PyTorch GPU surrogate)
- Real-time 3-phase 22 kV feeder/fault/arc circuit solver (+ OpenModelica FMU bridge)
- 5G NR / 4G LTE bidirectional link with EMI coupling (+ NVIDIA Sionna bridge)
- UR10e + 0.75 m IEC-60855 FRP hot-stick kinematics, CBF safety shield & shared autonomy
- NVIDIA Isaac Lab v3.0.0 GA environments for Hot-Line Clamp & FCO tasks
"""

__version__ = "0.1.0"
