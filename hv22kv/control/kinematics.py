"""Exact forward/inverse kinematics for UR10e + 0.75 m FRP hot-stick (pure NumPy).

Uses standard DH parameters from the Universal Robots UR10e datasheet.
Supports 5-DOF IK (3D tip position + 2D stick axis orientation, free roll around stick axis)
using Damped Least-Squares (DLS) to keep the metallic wrist `tool0` >= 0.70 m from energized phases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from hv22kv.constants import (
    GRAVITY,
    ROBOT_BASE_POS,
    TOOL_COM_OFFSET_M,
    TOOL_LENGTH_M,
    TOOL_MASS_KG,
    UR10E_DH_A,
    UR10E_DH_ALPHA,
    UR10E_DH_D,
    UR10E_HOME_Q,
    UR10E_JOINT_LIMITS_RAD,
)

# UR10e link masses (kg, Universal Robots UR10e datasheet: total ~33.5 kg)
UR10E_LINK_MASSES_KG = (7.369, 13.051, 3.989, 2.100, 1.980, 0.615)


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
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = base_pos
    jac = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        z_i = t[:3, 2]
        o_i = t[:3, 3]
        jac[:3, i] = np.cross(z_i, fk.tool_tip_w - o_i)
        jac[3:, i] = np.cross(z_i, fk.tool_axis_w)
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
