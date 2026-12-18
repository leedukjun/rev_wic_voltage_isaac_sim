"""1:1 physical parameters for the 22 kV medium-voltage grid in Vietnam, UR10e robot, and 5G network.

References:
- QCVN 25:2025/BCT (Thông tư 41/2025/TT-BCT, effective 08/08/2025, replacing QCVN 01:2020/BCT):
  * Table 1.1 (no temporary barrier): >1..15 kV = 0.70 m; >15..35 kV (22 kV) = 1.00 m.
  * Table 1.2 (with temporary barrier): >15..35 kV (22 kV) = 0.60 m.
  * Table 1.3 (live working >1 kV, min clearance to surrounding uninsulated live parts): >1..35 kV = 0.60 m.
- IEEE Std 516-2021 & IEC 61472:2013 (Live working - Minimum approach distances, ~0.65 m at 22 kV).
- IEC 60855-1 (Insulating foam-filled tubes and solid rods for live working).
- IEC 60282-2 (High-voltage expulsion fuse cutouts - FCO 24 kV).
- Universal Robots UR10e official datasheet (DH parameters, torque/velocity limits).
- TCVN / EVN BTLT 12m pole + ACSR-120/19 conductor specifications.

World coordinate frame (right-handed, Z-up, unit: meters):
- (0, 0, 0): Center of the BTLT spun-concrete pole base at ground level.
- +X: Direction from the pole toward the insulated bucket truck (parallel to the power line).
- +Y: Along the crossarm (Phase A = -1.10 m, Phase B = 0.00 m, Phase C = +1.10 m).
- +Z: Vertically upward.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
def _find_project_root() -> str:
    if "HV22KV_ROOT" in os.environ:
        return os.environ["HV22KV_ROOT"]
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here)


PROJECT_ROOT = _find_project_root()
ASSETS_USD_DIR = os.path.join(PROJECT_ROOT, "assets", "usd")
ASSETS_TEX_DIR = os.path.join(PROJECT_ROOT, "assets", "textures")
ASSETS_CAD_DIR = os.path.join(PROJECT_ROOT, "assets", "cad")
ASSETS_CC0_DIR = os.path.join(PROJECT_ROOT, "assets", "cc0_models")
ASSETS_OBJ_DIR = os.path.join(PROJECT_ROOT, "assets", "obj")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
ELMER_DIR = os.path.join(DATA_DIR, "elmer")
MODELICA_DIR = os.path.join(DATA_DIR, "modelica")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIELD_MAP_PATH = os.path.join(DATA_DIR, "field_map_22kv.npz")

# ---------------------------------------------------------------------------
# Fundamental physical constants
# ---------------------------------------------------------------------------
EPS0 = 8.8541878128e-12  # F/m
GRAVITY = 9.80665        # m/s^2

# ---------------------------------------------------------------------------
# 1. Three-phase 22 kV grid parameters (EVN, solidly grounded neutral)
# ---------------------------------------------------------------------------
GRID_FREQ_HZ = 50.0
GRID_OMEGA = 2.0 * math.pi * GRID_FREQ_HZ
V_LL_RMS_V = 22_000.0
V_MAX_SYS_RMS_V = 24_000.0
V_PHASE_RMS_V = V_LL_RMS_V / math.sqrt(3.0)     # 12,701.71 V RMS
V_PHASE_PEAK_V = V_PHASE_RMS_V * math.sqrt(2.0) # 17,962.92 V peak
BIL_V = 125_000.0                               # Basic Impulse Level (24 kV class)

PHASE_NAMES = ("A", "B", "C")
PHASE_ANGLES_RAD = (0.0, -2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0)
# Phase wire colors per TCVN / VN standard: A = Yellow, B = Green, C = Red
PHASE_COLORS_RGB = {
    "A": (0.92, 0.78, 0.12),
    "B": (0.14, 0.68, 0.28),
    "C": (0.86, 0.18, 0.16),
}

# 110/22 kV substation Thevenin source
SUBSTATION_SSC_VA = 500e6
SUBSTATION_X_OVER_R = 7.0
_Z_S_MAG = (V_LL_RMS_V ** 2) / SUBSTATION_SSC_VA
Z1_SOURCE_OHM = complex(
    _Z_S_MAG / math.sqrt(1.0 + SUBSTATION_X_OVER_R ** 2),
    _Z_S_MAG * SUBSTATION_X_OVER_R / math.sqrt(1.0 + SUBSTATION_X_OVER_R ** 2),
)
Z0_SOURCE_OHM = 0.8 * Z1_SOURCE_OHM

# ACSR-120/19 conductor
CONDUCTOR_RADIUS_M = 0.0076     # 15.2 mm outer diameter
CONDUCTOR_MASS_KG_M = 0.471
CONDUCTOR_AMPACITY_A = 390.0
CONDUCTOR_ROUGHNESS_M0 = 0.82   # stranded conductor surface roughness factor (Peek's law)
FEEDER_Z1_OHM_PER_KM = complex(0.244, 0.365)
FEEDER_Z0_OHM_PER_KM = complex(0.400, 1.150)  # Carson return (rho ~ 100 Ohm.m)
FEEDER_UPSTREAM_KM = 4.5                      # distance from 110/22 kV substation to pole

# Rated loads
FEEDER_LOAD_VA = 6.86e6         # ~180 A / phase at 22 kV
FEEDER_LOAD_PF = 0.90
TAP_CLAMP_LOAD_VA = 250e3       # Phase-C tap branch (~19.7 A)
TAP_CLAMP_PF = 0.90
FCO_LOAD_VA = 160e3             # single-phase transformer / Phase-C branch (~12.6 A)
FCO_LOAD_PF = 0.92

# ---------------------------------------------------------------------------
# 2. Electrical safety standards & ambient air properties
# ---------------------------------------------------------------------------
# QCVN 25:2025/BCT (22 kV is in >15..35 kV; the old 0.70 m belonged to 1..15 kV!):
# - Live-working threshold (Table 1.3, using specialized insulating tools): 0.60 m
#   (requires formal sign-off by a licensed electrical safety engineer for robotic live-line work).
# - No-barrier threshold (Table 1.1): 1.00 m (reported alongside in benchmarks; not met by a 0.82 m stick).
MAD_QCVN_LIVE_22KV_M = 0.60       # QCVN 25:2025/BCT Table 1.3 (>1..35 kV live working, outer metallic shell)
MAD_QCVN_NO_BARRIER_22KV_M = 1.00 # QCVN 25:2025/BCT Table 1.1 (>15..35 kV, no temporary barrier)
MAD_QCVN_22KV_M = MAD_QCVN_LIVE_22KV_M  # Active enforcement threshold (outer metallic shell to live/ground)
MAD_IEEE516_22KV_M = 0.65         # IEEE 516 phase-to-ground (T = 3.0)
MAD_PHASE_TO_PHASE_M = 0.60       # phase-to-phase minimum approach distance (Table 1.3)
MAD_INSULATED_TIP_OTHER_M = 0.25  # CBF threshold for insulated hot-stick tip relative to non-target phases
UR10E_WRIST_SHELL_RADIUS_M = 0.058  # Conservative outer housing radius of UR10e wrist_1/2/3 (for GPU CBF)
# Maximum allowed unobserved ("blind") tip travel during remote network + video loop delay (m).
# Used to derate teleop/shared speed via v_cap = BLIND_TRAVEL_BUDGET_M / loop_delay_s.
BLIND_TRAVEL_BUDGET_M = 0.025
FLASHOVER_HARD_GAP_M = 0.025    # forced breakdown gap (~18 kV peak + overvoltage + humidity)
AIR_BREAKDOWN_STP_KV_M = 3000.0 # 30 kV/cm = 3000 kV/m (peak, dry air at STP)
AIR_TEMP_C = 32.0               # outdoor ambient temperature in Vietnam (C)
AIR_PRESSURE_KPA = 101.0        # atmospheric pressure (kPa)
AIR_REL_HUMIDITY = 0.75         # 75% relative humidity

# CBF warning/blocking thresholds for RMS electric field on the metallic UR10e wrist (tool0)
E_WARN_WRIST_KV_M = 10.0        # kV/m RMS (ICNIRP 2010 50 Hz occupational reference level)
E_LIMIT_WRIST_KV_M = 25.0       # kV/m RMS (CBF barrier for metallic parts)
E_CORONA_SAFE_TIP_KV_M = 1800.0 # kV/m RMS (local corona discharge warning)

# FRP insulated aerial boom insulation (ANSI A92.2 / IEEE 516)
BOOM_INSULATION_DRY_OHM = 500e6   # 500 MOhm -> I_leak ~ 25.4 uA at 12.7 kV
BOOM_INSULATION_WET_OHM = 60e6    # 60 MOhm (wet/contaminated) -> I_leak ~ 211 uA (exceeds threshold)
BOOM_LEAKAGE_WARN_A = 50e-6       # 50 uA
BOOM_LEAKAGE_TRIP_A = 100e-6      # 100 uA (halt live-line work)

# ---------------------------------------------------------------------------
# 3. 12 m BTLT spun-concrete pole geometry (1.8 m buried -> 10.2 m above ground)
# ---------------------------------------------------------------------------
POLE_HEIGHT_M = 10.20
POLE_R_BASE_M = 0.175
POLE_R_TOP_M = 0.095
POLE_CENTER_XY = (0.0, 0.0)

# Main 24 kV insulator crossarm (L75x75x8 steel angle, 2.40 m long)
MAIN_XARM_X = 0.14
MAIN_XARM_Z = 9.80
MAIN_XARM_LEN_Y = 2.40
MAIN_XARM_SECTION = 0.075

# 24 kV pin insulator
INSULATOR_HEIGHT_M = 0.28
INSULATOR_RADIUS_M = 0.085

# Center (y, z) coordinates of the 3 main conductors (running along X-axis)
CONDUCTOR_SPAN_HALF_X = 6.0     # conductor span length displayed in scene [-6, +6] m
CONDUCTOR_YZ: Dict[str, Tuple[float, float]] = {
    "A": (-1.10, 10.10),
    "B": (0.00, 10.50),         # pole-top insulator (isosceles triangle layout, d_AB = 1.17 m)
    "C": (1.10, 10.10),         # primary target phase
}
INSULATOR_BASES: Dict[str, Tuple[float, float, float]] = {
    "A": (MAIN_XARM_X, -1.10, MAIN_XARM_Z + 0.5 * MAIN_XARM_SECTION),
    "B": (0.0, 0.0, POLE_HEIGHT_M),
    "C": (MAIN_XARM_X, 1.10, MAIN_XARM_Z + 0.5 * MAIN_XARM_SECTION),
}

# Auxiliary crossarm for 24 kV dropout fuse cutout FCO (L75x75x8, 2.20 m long)
FCO_XARM_X = 0.16
FCO_XARM_Z = 8.95
FCO_XARM_LEN_Y = 2.20
FCO_XARM_SECTION = 0.075
FCO_PHASE_Y: Dict[str, float] = {"A": -0.85, "B": 0.00, "C": 0.85}
FCO_HINGE_X = 0.48
FCO_HINGE_Z = 8.85
FCO_TUBE_LEN_M = 0.38
FCO_TUBE_RADIUS_M = 0.018
FCO_TUBE_MASS_KG = 0.42
FCO_ANGLE_CLOSED_RAD = math.radians(15.0)   # tilted 15 deg toward +X relative to +Z
FCO_ANGLE_OPEN_RAD = math.radians(135.0)    # dropped open downward toward +X, -Z
FCO_LATCH_BREAK_ANGLE_RAD = math.radians(17.0)

def fco_ring_pos(phase: str, angle_rad: float) -> Tuple[float, float, float]:
    """Position of the pull-ring at the top of the FCO fuse tube by rotation angle around +Y."""
    y = FCO_PHASE_Y[phase]
    x = FCO_HINGE_X + FCO_TUBE_LEN_M * math.sin(angle_rad)
    z = FCO_HINGE_Z + FCO_TUBE_LEN_M * math.cos(angle_rad)
    return (x, y, z)

FCO_C_RING_CLOSED = fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD)
FCO_C_RING_OPEN = fco_ring_pos("C", FCO_ANGLE_OPEN_RAD)

# Task 1 operating point: hot-line tap clamp on Phase C (>= 0.72 m from FCO jumper)
CLAMP_TARGET_PHASE = "C"
CLAMP_TARGET_X = 1.30
CLAMP_TARGET_POS = (CLAMP_TARGET_X, CONDUCTOR_YZ["C"][0], CONDUCTOR_YZ["C"][1])
CLAMP_MASS_KG = 0.65
CLAMP_TORQUE_NOMINAL_NM = 25.0  # nominal tightening torque for 22 kV hot-line clamp

# ---------------------------------------------------------------------------
# 4. UR10e robot + 0.82 m FRP hot-stick + insulated bucket
# ---------------------------------------------------------------------------
# Positioned so the UR10e wrist stays in its 0.58-0.98 m natural band across all clamp & FCO waypoints
# (prevents elbow-down jackknifing into the pedestal, base_link, or shoulder_link).
ROBOT_BASE_POS = (1.80, 1.92, 8.75)
ROBOT_BASE_QUAT_XYZW = (0.0, 0.0, 0.0, 1.0)  # Isaac Lab v3.0.0 GA convention
BUCKET_FLOOR_Z = 7.35
BUCKET_SIZE_XYZ = (1.05, 0.90, 0.72)  # bucket rim top 8.07 m (rolled lip ~8.11 m) < lowest wrist ~8.40 m
BUCKET_CENTER_XY = (1.94, 2.04)

TOOL_LENGTH_M = 0.82            # FRP hot-stick (IEC 60855-1), ensuring tool0 >= 0.79 m (> 0.70 m MAD)
TOOL_RADIUS_M = 0.018
TOOL_MASS_KG = 1.65
TOOL_COM_OFFSET_M = 0.42

# Standard Universal Robots UR10e DH parameters (units: m, rad)
# https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
UR10E_DH_A = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
UR10E_DH_D = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
UR10E_DH_ALPHA = (math.pi / 2.0, 0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0)

UR10E_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
UR10E_EFFORT_LIMITS_NM = (330.0, 330.0, 150.0, 56.0, 56.0, 56.0)
UR10E_VEL_LIMITS_RAD_S = (2.094, 2.094, 3.141, 3.141, 3.141, 3.141)  # 120/180 deg/s
UR10E_JOINT_LIMITS_RAD = tuple((-2.0 * math.pi, 2.0 * math.pi) for _ in range(6))
UR10E_MAX_REACH_M = 1.30
UR10E_SAFE_WRIST_REACH_M = 1.18

# Safe elbow-up home posture (upper arm above horizontal, elbow/forearm clear of pedestal & bucket)
UR10E_HOME_Q = (
    math.radians(-135.0),
    math.radians(-110.0),
    math.radians(-105.0),
    math.radians(-95.0),
    math.radians(-85.0),
    math.radians(0.0),
)

# Preferred hot-stick axis directions (unit vectors, world frame)
# Task 1 (Phase-C clamp): angled upward so tool0 stays >= 0.80 m from both Phase C and FCO jumper
_clamp_norm = math.sqrt(0.12 ** 2 + 0.45 ** 2 + 0.885 ** 2)
TOOL_AXIS_CLAMP = (0.12 / _clamp_norm, -0.45 / _clamp_norm, 0.885 / _clamp_norm)
# Task 2 (Phase-C FCO): diagonal horizontal reach from bucket to FCO C pull-ring (tool0 >= 0.795 m from fco_top_C)
_fco_norm = math.sqrt(0.75 ** 2 + 0.64 ** 2 + 0.16 ** 2)
TOOL_AXIS_FCO = (-0.75 / _fco_norm, -0.64 / _fco_norm, 0.16 / _fco_norm)

# ---------------------------------------------------------------------------
# 5. Simulation timing parameters
# ---------------------------------------------------------------------------
SIM_DT = 1.0 / 120.0            # 120 Hz physics
DECIMATION = 6                  # 20 Hz AI / teleop control loop (50 ms)
CTRL_DT = SIM_DT * DECIMATION   # 0.05 s
LOCAL_CO_SIM_DT = 0.01          # 100 Hz for standalone CPU benchmark (finer than 5G jitter)

# 3D electric field map grid (covering full workspace around pole top + bucket)
FIELD_GRID_MIN = (-0.30, -1.60, 7.80)
FIELD_GRID_MAX = (2.40, 2.20, 11.20)
FIELD_GRID_SHAPE = (37, 51, 45)  # ~7.5 cm grid spacing
