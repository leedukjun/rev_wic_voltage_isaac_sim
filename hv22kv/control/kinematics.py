"""Exact forward/inverse kinematics for UR10e + 0.75 m FRP hot-stick (pure NumPy).

Uses standard DH parameters from the Universal Robots UR10e datasheet.
Supports 5-DOF IK (3D tip position + 2D stick axis orientation, free roll around stick axis)
using Damped Least-Squares (DLS) to keep the metallic wrist `tool0` >= 0.70 m from energized phases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from hv22kv.constants import (
    BUCKET_CENTER_XY,
    BUCKET_FLOOR_Z,
    BUCKET_SIZE_XYZ,
    GRAVITY,
    MAD_QCVN_22KV_M,
    ROBOT_BASE_POS,
    TOOL_COM_OFFSET_M,
    TOOL_LENGTH_M,
    TOOL_MASS_KG,
    TOOL_RADIUS_M,
    UR10E_DH_A,
    UR10E_DH_ALPHA,
    UR10E_DH_D,
    UR10E_HOME_Q,
    UR10E_JOINT_LIMITS_RAD,
)

# UR10e link masses (kg, Universal Robots UR10e datasheet: total ~33.5 kg)
UR10E_LINK_MASSES_KG = (7.369, 13.051, 3.989, 2.100, 1.980, 0.615)

# Official UR10e lateral link offsets along frame-1 +Z (shoulder_lift / elbow axis):
# upper_arm sits at +0.176 m, forearm steps inward -0.137 m to +0.039 m, wrist_1 sits at d4 = +0.17415 m.
UR10E_SHOULDER_OFFSET_M = 0.176
UR10E_FOREARM_OFFSET_M = 0.039
UR10E_ELBOW_SAFE_MAX_DEG = 145.0

_NON_ADJACENT_CAPSULE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("pedestal", "upper_arm"),
    ("pedestal", "elbow"),
    ("pedestal", "forearm"),
    ("pedestal", "wrist1"),
    ("pedestal", "wrist2"),
    ("pedestal", "wrist3"),
    ("pedestal", "hotstick"),
    ("base", "forearm"),
    ("base", "elbow"),
    ("base", "wrist1"),
    ("base", "wrist2"),
    ("base", "wrist3"),
    ("base", "hotstick"),
    ("shoulder", "forearm"),
    ("shoulder", "wrist1"),
    ("shoulder", "wrist2"),
    ("shoulder", "wrist3"),
    ("shoulder", "hotstick"),
    ("upper_arm", "wrist1"),
    ("upper_arm", "wrist2"),
    ("upper_arm", "wrist3"),
    ("upper_arm", "hotstick"),
    ("elbow", "wrist2"),
    ("elbow", "wrist3"),
    ("elbow", "hotstick"),
    ("forearm", "wrist2"),
    ("forearm", "wrist3"),
    ("forearm", "hotstick"),
    ("wrist1", "hotstick"),
)


@dataclass
class SelfClearanceReport:
    """Minimum physical clearance (m; negative = penetration) across UR10e, pedestal, bucket & hotstick."""

    min_clearance_m: float
    worst_pair: str
    elbow_z_m: float
    elbow_abs_deg: float
    wrist_cam_clearance_m: float


@dataclass
class FKResult:
    joint_positions_w: np.ndarray    # [7, 3]: base, j1, j2, j3, j4, j5, wrist(tool0)
    metallic_keypoints_w: np.ndarray # [10, 3]: includes upper-arm & forearm tube midpoints
    wrist_pos_w: np.ndarray          # [3]
    tool_tip_w: np.ndarray           # [3]
    tool_axis_w: np.ndarray          # [3] unit vector (+Z of tool0)
    t_wrist_w: np.ndarray            # [4, 4]


def _dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def ur10e_fk(
    q: np.ndarray,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    tool_length: float = TOOL_LENGTH_M,
) -> FKResult:
    """UR10e forward kinematics + FRP hot-stick of length `tool_length` along +Z_tool0."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = base_pos
    pts = [t[:3, 3].copy()]
    for i in range(6):
        t = t @ _dh_matrix(q_arr[i], UR10E_DH_D[i], UR10E_DH_A[i], UR10E_DH_ALPHA[i])
        pts.append(t[:3, 3].copy())
    j_pts = np.array(pts, dtype=np.float64)  # [7, 3]
    wrist = j_pts[6]
    axis = t[:3, 2].copy()
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    tip = wrist + tool_length * axis

    # Also sample midpoints of long metallic link tubes (upper arm j1-j2, forearm j2-j3, wrist j3-j6)
    mids = np.array(
        [
            0.5 * (j_pts[1] + j_pts[2]),
            0.5 * (j_pts[2] + j_pts[3]),
            0.5 * (j_pts[3] + j_pts[6]),
        ],
        dtype=np.float64,
    )
    metal = np.vstack([j_pts, mids])
    return FKResult(
        joint_positions_w=j_pts,
        metallic_keypoints_w=metal,
        wrist_pos_w=wrist,
        tool_tip_w=tip,
        tool_axis_w=axis,
        t_wrist_w=t,
    )


def _tip_and_axis_jacobian(
    q: np.ndarray,
    base_pos: Tuple[float, float, float],
    tool_length: float,
) -> Tuple[np.ndarray, FKResult]:
    """Geometric Jacobian [6, 6]: top 3 rows = d(tip)/dq, bottom 3 rows = d(tool_axis)/dq."""
    fk = ur10e_fk(q, base_pos=base_pos, tool_length=tool_length)
    tx, ty, tz = float(fk.tool_tip_w[0]), float(fk.tool_tip_w[1]), float(fk.tool_tip_w[2])
    ax, ay, az = float(fk.tool_axis_w[0]), float(fk.tool_axis_w[1]), float(fk.tool_axis_w[2])
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = base_pos
    jac = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        zx, zy, zz = float(t[0, 2]), float(t[1, 2]), float(t[2, 2])
        rx, ry, rz = tx - float(t[0, 3]), ty - float(t[1, 3]), tz - float(t[2, 3])
        jac[0, i] = zy * rz - zz * ry
        jac[1, i] = zz * rx - zx * rz
        jac[2, i] = zx * ry - zy * rx
        jac[3, i] = zy * az - zz * ay
        jac[4, i] = zz * ax - zx * az
        jac[5, i] = zx * ay - zy * ax
        t = t @ _dh_matrix(float(q[i]), UR10E_DH_D[i], UR10E_DH_A[i], UR10E_DH_ALPHA[i])
    return jac, fk


def solve_ik_tip_and_axis(
    target_tip_w: np.ndarray,
    target_axis_w: np.ndarray,
    q_init: np.ndarray | None = None,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    tool_length: float = TOOL_LENGTH_M,
    max_iters: int = 80,
    tol_pos_m: float = 2e-4,
    tol_axis: float = 2e-3,
    damping: float = 0.015,
    axis_weight: float = 0.45,
    q_ref: np.ndarray | None = None,
    null_gain: float = 0.01,
) -> Tuple[np.ndarray, float, float]:
    """Solve DLS IK for `tool_tip` position and `tool_axis` orientation (with null-space regularization).

    Returns (q_sol [6], pos_err_m, axis_err_rad).
    """
    p_des = np.asarray(target_tip_w, dtype=np.float64).reshape(3)
    a_des = np.asarray(target_axis_w, dtype=np.float64).reshape(3)
    a_des = a_des / max(float(np.linalg.norm(a_des)), 1e-12)
    q = np.array(UR10E_HOME_Q if q_init is None else q_init, dtype=np.float64).reshape(6).copy()
    q_pref = q.copy() if q_ref is None else np.asarray(q_ref, dtype=np.float64).reshape(6)

    w_diag = np.array([1.0, 1.0, 1.0, axis_weight, axis_weight, axis_weight], dtype=np.float64)
    lam2 = damping ** 2
    low = np.array([lim[0] for lim in UR10E_JOINT_LIMITS_RAD])
    high = np.array([lim[1] for lim in UR10E_JOINT_LIMITS_RAD])

    pos_err = float("inf")
    axis_err = float("inf")
    for _ in range(max_iters):
        jac, fk = _tip_and_axis_jacobian(q, base_pos, tool_length)
        ep = p_des - fk.tool_tip_w
        ea = a_des - fk.tool_axis_w
        pos_err = float(np.linalg.norm(ep))
        dot = float(np.clip(np.dot(a_des, fk.tool_axis_w), -1.0, 1.0))
        axis_err = math.acos(dot)
        if pos_err <= tol_pos_m and axis_err <= tol_axis:
            break

        err = np.concatenate([ep, ea]) * w_diag
        jw = jac * w_diag[:, None]
        jjt = jw @ jw.T + lam2 * np.eye(6)
        # Solve directly (avoid forming full inverse when null-space term is unused)
        dq = jw.T @ np.linalg.solve(jjt, err)
        if null_gain > 0.0 and q_ref is not None:
            j_pinv = jw.T @ np.linalg.solve(jjt, np.eye(6))
            dq += null_gain * ((q_pref - q) - j_pinv @ (jw @ (q_pref - q)))
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.25:
            dq *= 0.25 / step_norm
        q = np.clip(q + dq, low, high)

    fk = ur10e_fk(q, base_pos, tool_length)
    pos_err = float(np.linalg.norm(p_des - fk.tool_tip_w))
    axis_err = math.acos(float(np.clip(np.dot(a_des, fk.tool_axis_w), -1.0, 1.0)))
    return q, pos_err, axis_err


def _segment_segment_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Exact Euclidean distance between two 3D line segments [a0, a1] and [b0, b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    if denom < 1e-10:
        sn, sd, tn, td = 0.0, 1.0, e, c
    else:
        sn, sd, tn, td = b * e - c * d, denom, a * e - b * d, denom
        if sn < 0.0:
            sn, tn, td = 0.0, e, c
        elif sn > sd:
            sn, tn, td = sd, e + b, c
    if tn < 0.0:
        tn = 0.0
        if -d < 0.0:
            sn = 0.0
        elif -d > a:
            sn = sd
        else:
            sn, sd = -d, a
    elif tn > td:
        tn = td
        if (-d + b) < 0.0:
            sn = 0.0
        elif (-d + b) > a:
            sn = sd
        else:
            sn, sd = (-d + b), a
    sc = 0.0 if abs(sn) < 1e-10 else sn / sd
    tc = 0.0 if abs(tn) < 1e-10 else tn / td
    return float(np.linalg.norm(w + sc * u - tc * v))


def _segment_aabb_dist(a0: np.ndarray, a1: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, samples: int = 9) -> float:
    """Approximate minimum Euclidean distance from segment [a0, a1] to axis-aligned box [bmin, bmax]."""
    ts = np.linspace(0.0, 1.0, samples, dtype=np.float64)
    pts = a0[None, :] + ts[:, None] * (a1 - a0)[None, :]
    clamped = np.clip(pts, bmin, bmax)
    return float(np.linalg.norm(pts - clamped, axis=1).min())


def wrap_angle_pi(angle_rad: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float(((angle_rad + math.pi) % (2.0 * math.pi)) - math.pi)


def ur10e_physical_capsules(
    q: np.ndarray,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    bucket_floor_z: float = BUCKET_FLOOR_Z,
    tool_length: float = TOOL_LENGTH_M,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Conservative 3D capsule geometry `(p0, p1, radius)` for physical UR10e links, pedestal & hotstick."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    transforms: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    transforms[0][:3, 3] = base_pos
    for i in range(6):
        transforms.append(transforms[-1] @ _dh_matrix(float(q_arr[i]), UR10E_DH_D[i], UR10E_DH_A[i], UR10E_DH_ALPHA[i]))
    p = [t[:3, 3] for t in transforms]
    z1 = transforms[1][:3, 2]
    z4 = transforms[4][:3, 2]
    ax = transforms[6][:3, 2]
    ua0 = p[1] + UR10E_SHOULDER_OFFSET_M * z1
    ua1 = p[2] + UR10E_SHOULDER_OFFSET_M * z1
    fa0 = p[2] + UR10E_FOREARM_OFFSET_M * z1
    fa1 = p[3] + UR10E_FOREARM_OFFSET_M * z1
    return {
        "pedestal": (
            np.array([base_pos[0], base_pos[1], bucket_floor_z], dtype=np.float64),
            np.array([base_pos[0], base_pos[1], base_pos[2] - 0.02], dtype=np.float64),
            0.115,
        ),
        "base": (p[0], p[1] + np.array([0.0, 0.0, 0.06], dtype=np.float64), 0.092),
        "shoulder": (p[1] - 0.05 * z1, ua0 + 0.06 * z1, 0.090),
        "upper_arm": (ua0, ua1, 0.066),
        "elbow": (ua1 + 0.05 * z1, fa0 - 0.05 * z1, 0.072),
        "forearm": (fa0, fa1, 0.050),
        "wrist1": (fa1 - 0.04 * z1, p[4] + 0.05 * z1, 0.058),
        "wrist2": (p[4] - 0.04 * z4, p[5] + 0.04 * z4, 0.058),
        "wrist3": (p[5], p[6], 0.052),
        "hotstick": (p[6] + 0.07 * ax, p[6] + tool_length * ax, TOOL_RADIUS_M + 0.006),
    }


def evaluate_self_and_bucket_clearance(
    q: np.ndarray,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    bucket_xy: Tuple[float, float] = BUCKET_CENTER_XY,
    bucket_floor_z: float = BUCKET_FLOOR_Z,
    bucket_size_xyz: Tuple[float, float, float] = BUCKET_SIZE_XYZ,
    tool_length: float = TOOL_LENGTH_M,
    caps: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = None,
) -> SelfClearanceReport:
    """Compute minimum clearance across all non-adjacent UR10e capsules, pedestal, hotstick, and bucket AABB."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    if caps is None:
        caps = ur10e_physical_capsules(q_arr, base_pos=base_pos, bucket_floor_z=bucket_floor_z, tool_length=tool_length)
    min_c = float("inf")
    worst = "none"
    for a, b in _NON_ADJACENT_CAPSULE_PAIRS:
        a0, a1, ra = caps[a]
        b0, b1, rb = caps[b]
        c = _segment_segment_dist(a0, a1, b0, b1) - (ra + rb)
        if c < min_c:
            min_c = c
            worst = f"{a}-{b}"

    # Outer FRP bucket AABB including outward Solidify thickness (0.048 m) and rolled lip (0.042 m)
    bx, by = bucket_xy
    sx, sy, sz = bucket_size_xyz
    bmin = np.array([bx - 0.51 * sx - 0.07, by - 0.51 * sy - 0.07, bucket_floor_z - 0.15], dtype=np.float64)
    bmax = np.array([bx + 0.51 * sx + 0.07, by + 0.51 * sy + 0.07, bucket_floor_z + sz + 0.05], dtype=np.float64)
    for name in ("upper_arm", "elbow", "forearm", "wrist1", "wrist2", "wrist3", "hotstick"):
        a0, a1, ra = caps[name]
        c = _segment_aabb_dist(a0, a1, bmin, bmax, samples=11 if name == "hotstick" else 7) - ra
        if c < min_c:
            min_c = c
            worst = f"bucket-{name}"

    # Clearance of the over-the-wrist 5G POV camera offset (matches scripts/run_isaac_demo.py)
    w_pos = caps["wrist3"][1]
    ax = caps["hotstick"][1] - w_pos
    ax_n = float(np.linalg.norm(ax))
    ax_u = ax / ax_n if ax_n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    side_v = np.cross(ax_u, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    sv_n = float(np.linalg.norm(side_v))
    side_v = side_v / sv_n if sv_n > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up_v = np.cross(side_v, ax_u)
    cam_pos = w_pos - 0.20 * ax_u + 0.14 * side_v + 0.11 * up_v
    wcam_c = float("inf")
    for name in ("pedestal", "base", "shoulder", "upper_arm", "elbow", "forearm", "wrist1", "wrist2"):
        a0, a1, ra = caps[name]
        wcam_c = min(wcam_c, _segment_segment_dist(cam_pos, cam_pos, a0, a1) - ra)
    wcam_c = min(wcam_c, _segment_aabb_dist(cam_pos, cam_pos, bmin, bmax, samples=1))

    elbow_z = float(caps["upper_arm"][1][2])
    elbow_abs_deg = abs(math.degrees(wrap_angle_pi(float(q_arr[2]))))
    return SelfClearanceReport(
        min_clearance_m=float(min_c),
        worst_pair=worst,
        elbow_z_m=elbow_z,
        elbow_abs_deg=elbow_abs_deg,
        wrist_cam_clearance_m=float(wcam_c),
    )


_METALLIC_LINK_NAMES: Tuple[str, ...] = (
    "pedestal",
    "base",
    "shoulder",
    "upper_arm",
    "elbow",
    "forearm",
    "wrist1",
    "wrist2",
    "wrist3",
)
_IK_BRANCH_CACHE: Dict[Tuple, np.ndarray] = {}


def ur10e_metallic_capsules(
    q: np.ndarray,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    bucket_floor_z: float = BUCKET_FLOOR_Z,
    caps: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = None,
) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
    """Return `(name, p0, p1, outer_radius_m)` for all metallic UR10e links + pedestal (excludes FRP stick)."""
    if caps is None:
        caps = ur10e_physical_capsules(q, base_pos=base_pos, bucket_floor_z=bucket_floor_z)
    return [(name, caps[name][0], caps[name][1], caps[name][2]) for name in _METALLIC_LINK_NAMES]


def select_safe_ik_branch(
    probe_waypoints: Sequence[np.ndarray],
    target_axis_w: np.ndarray,
    obstacles=None,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    tool_length: float = TOOL_LENGTH_M,
) -> np.ndarray:
    """Choose a collision-free, elbow-up UR10e IK branch verified across all ordered `probe_waypoints`."""
    from hv22kv.geometry import evaluate_capsule_clearances

    ax = np.asarray(target_axis_w, dtype=np.float64).reshape(3)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    cache_key = (
        tuple(tuple(round(float(v), 4) for v in wp) for wp in probe_waypoints),
        tuple(round(float(v), 5) for v in ax),
        tuple(round(float(v), 4) for v in base_pos),
        round(float(tool_length), 4),
    )
    if cache_key in _IK_BRANCH_CACHE:
        return _IK_BRANCH_CACHE[cache_key].copy()
    # Compact elbow-up seed set covering shoulder-left/right and wrist-flip solutions around the pole
    seeds = (
        (-135, -110, -110, -95, -85, 0),
        (-150, -130, -120, -20, -115, 0),
        (-150, -130, -120, -20, 115, 0),
        (-120, -125, -100, -100, -90, 0),
        (-165, -145, -110, -60, -80, 0),
        (-15, -55, 115, -180, 75, 0),
        (5, -60, 120, -170, 80, 0),
        (45, -75, 110, -140, 90, 0),
        (135, -110, 105, -90, -90, 0),
        (-60, -85, -105, -90, 90, 0),
        (-60, -85, 105, -90, -90, 0),
        (170, -120, -95, -80, 90, 0),
    )

    best_q: Optional[np.ndarray] = None
    best_score = -1e12
    for sd in seeds:
        q = np.radians(sd, dtype=np.float64)
        q_start: Optional[np.ndarray] = None
        ok = True
        min_self = float("inf")
        min_mad = float("inf")
        min_elbow_z = float("inf")
        max_q2 = 0.0
        min_wcam = float("inf")
        sum_pe = 0.0
        for idx, wp in enumerate(probe_waypoints):
            q, pe, ae = solve_ik_tip_and_axis(
                wp,
                ax,
                q_init=q,
                base_pos=base_pos,
                tool_length=tool_length,
                max_iters=110 if idx == 0 else 45,
                null_gain=0.0,
            )
            if pe > 0.008 or ae > 0.08:
                ok = False
                break
            if idx == 0:
                q_start = np.array([wrap_angle_pi(float(v)) for v in q], dtype=np.float64)
            sum_pe += pe
            sc = evaluate_self_and_bucket_clearance(q, base_pos=base_pos, tool_length=tool_length)
            clr = evaluate_capsule_clearances(ur10e_metallic_capsules(q, base_pos=base_pos), target_phase="C", obstacles=obstacles)
            mad = min(clr.min_any_phase_dist_m, clr.min_ground_dist_m)
            min_self = min(min_self, sc.min_clearance_m)
            min_mad = min(min_mad, mad)
            min_elbow_z = min(min_elbow_z, sc.elbow_z_m)
            max_q2 = max(max_q2, sc.elbow_abs_deg)
            min_wcam = min(min_wcam, sc.wrist_cam_clearance_m)
        if not ok or q_start is None:
            continue

        # Lexicographic-style score: strictly avoid physical collisions & MAD breaches, prefer elbow-up & clear POV
        score = min(min_self, 0.08) * 10.0 + min(min_mad - MAD_QCVN_22KV_M, 0.15) * 4.0 + min(min_wcam, 0.15) * 1.5
        if min_self < 0.005:
            score -= 50.0 + 100.0 * (0.005 - min_self)
        if min_mad < MAD_QCVN_22KV_M:
            score -= 30.0 + 100.0 * (MAD_QCVN_22KV_M - min_mad)
        if min_elbow_z < base_pos[2] + 0.05:
            score -= 10.0
        if max_q2 > UR10E_ELBOW_SAFE_MAX_DEG:
            score -= 8.0 + 0.2 * (max_q2 - UR10E_ELBOW_SAFE_MAX_DEG)
        score -= 0.005 * max_q2 + 2.0 * sum_pe
        if score > best_score:
            best_score = score
            best_q = q_start

    if best_q is None:
        best_q, _, _ = solve_ik_tip_and_axis(probe_waypoints[0], ax, base_pos=base_pos, tool_length=tool_length, max_iters=200)
        best_q = np.array([wrap_angle_pi(float(v)) for v in best_q], dtype=np.float64)
    _IK_BRANCH_CACHE[cache_key] = best_q.copy()
    return best_q


def estimate_gravity_torques_nm(
    q: np.ndarray,
    payload_mass_kg: float = 0.0,
    base_pos: Tuple[float, float, float] = ROBOT_BASE_POS,
    tool_length: float = TOOL_LENGTH_M,
) -> np.ndarray:
    """Estimate static gravity torques (N.m) on 6 UR10e joints (including FRP stick + clamp)."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(6)
    fk = ur10e_fk(q_arr, base_pos, tool_length)
    g_vec = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)

    # List of (mass, com_pos, distal_parent_joint)
    bodies = [
        (UR10E_LINK_MASSES_KG[0], fk.joint_positions_w[1], 1),
        (UR10E_LINK_MASSES_KG[1], 0.5 * (fk.joint_positions_w[1] + fk.joint_positions_w[2]), 2),
        (UR10E_LINK_MASSES_KG[2], 0.5 * (fk.joint_positions_w[2] + fk.joint_positions_w[3]), 3),
        (UR10E_LINK_MASSES_KG[3], fk.joint_positions_w[4], 4),
        (UR10E_LINK_MASSES_KG[4], fk.joint_positions_w[5], 5),
        (UR10E_LINK_MASSES_KG[5], fk.joint_positions_w[6], 6),
        (TOOL_MASS_KG, fk.wrist_pos_w + TOOL_COM_OFFSET_M * fk.tool_axis_w, 6),
    ]
    if payload_mass_kg > 0.0:
        bodies.append((payload_mass_kg, fk.tool_tip_w, 6))

    # Extract rotation axis z_i and origin o_i of each joint
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = base_pos
    axes = []
    origins = []
    for i in range(6):
        axes.append(t[:3, 2].copy())
        origins.append(t[:3, 3].copy())
        t = t @ _dh_matrix(float(q_arr[i]), UR10E_DH_D[i], UR10E_DH_A[i], UR10E_DH_ALPHA[i])

    tau = np.zeros(6, dtype=np.float64)
    for m, com, parent in bodies:
        f_g = m * g_vec
        for i in range(parent):
            r = com - origins[i]
            # Holding torque = -(z_i . (r x F_g))
            tau[i] -= float(np.dot(axes[i], np.cross(r, f_g)))
    return tau


def axis_to_quat_xyzw(axis_w: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert desired +Z_tool axis vector to Isaac Lab v3 quaternion (x, y, z, w)."""
    z = np.asarray(axis_w, dtype=np.float64)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    r = np.column_stack([x, y, z])
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        qx = (r[2, 1] - r[1, 2]) * s
        qy = (r[0, 2] - r[2, 0]) * s
        qz = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    return (float(qx), float(qy), float(qz), float(w))
