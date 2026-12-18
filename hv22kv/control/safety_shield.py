"""Electrical Control Barrier Function (CBF) safety shield for 22 kV robot.

Filters desired velocity `v_des` (from human + AI) via Dykstra's projection onto the
intersection of CBF half-spaces:
    n_k^T * v >= -alpha_k * h_k(x)

Guarantees:
1. Every metallic point on UR10e (especially wrist `tool0`) stays >= MAD_QCVN_22KV_M (0.70 m)
   from ALL 3 energized phases and grounded structures (pole, 2 crossarms).
2. Insulated hot-stick tip `tool_tip` stays >= 0.25 m from NON-target phases and >= 0.14 m from ground.
3. Wrist RMS electric field `E_wrist <= E_LIMIT_WRIST_KV_M`.
4. Wrist working radius `||wrist - base|| <= UR10E_SAFE_WRIST_REACH_M`.
5. Triggers E-STOP on relay trip, open breaker, or boom leakage current >= 100 uA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from hv22kv.constants import (
    E_LIMIT_WRIST_KV_M,
    MAD_INSULATED_TIP_OTHER_M,
    MAD_QCVN_22KV_M,
    PHASE_NAMES,
    ROBOT_BASE_POS,
    TOOL_LENGTH_M,
    UR10E_SAFE_WRIST_REACH_M,
)
from hv22kv.electrical.circuit_grid import CircuitState, FaultType
from hv22kv.geometry import (
    CapsuleObstacle,
    point_to_pole_surface,
    point_to_segment_dist_and_normal,
    segment_segment_dist_and_normal,
    segment_to_pole_surface,
)


@dataclass
class ShieldOutput:
    v_safe: np.ndarray            # [3] CBF-filtered safe velocity (m/s)
    intervened: bool              # True if CBF modified v_des
    intervention_mag_m_s: float   # ||v_safe - v_des||
    min_barrier_h: float          # minimum barrier value h_k (m)
    active_constraint: str
    estop: bool
    estop_reason: str


def _project_halfspaces(
    v_des: np.ndarray,
    constraints: List[Tuple[np.ndarray, float, str]],
    max_iters: int = 24,
) -> Tuple[np.ndarray, str]:
    """Dykstra's projection onto intersection of half-spaces a_k^T v >= b_k."""
    if not constraints:
        return v_des.copy(), "none"
    v = v_des.copy()
    increments = [np.zeros_like(v) for _ in constraints]
    active_name = "none"
    worst_viol = 0.0

    for _ in range(max_iters):
        changed = False
        for i, (a, b, name) in enumerate(constraints):
            y = v - increments[i]
            aa = float(np.dot(a, a))
            if aa < 1e-12:
                continue
            viol = b - float(np.dot(a, y))
            if viol > 0.0:
                p = y + (viol / aa) * a
                if viol > worst_viol:
                    worst_viol = viol
                    active_name = name
                changed = True
            else:
                p = y
            increments[i] = p - y
            v = p
        if not changed:
            break
    return v, active_name


class ElectricalCBFSafetyShield:
    def __init__(
        self,
        obstacles: List[CapsuleObstacle],
        mad_metal_m: float = MAD_QCVN_22KV_M,
        mad_tip_other_m: float = MAD_INSULATED_TIP_OTHER_M,
        mad_tip_ground_m: float = 0.14,
        e_limit_wrist_kv_m: float = E_LIMIT_WRIST_KV_M,
        alpha_dist: float = 4.0,
        alpha_field: float = 3.0,
        max_tip_speed_m_s: float = 0.55,
        shell_margin_m: float = 0.015,
        enabled: bool = True,
    ) -> None:
        self.obstacles = obstacles
        self.mad_metal_m = mad_metal_m
        self.mad_tip_other_m = mad_tip_other_m
        self.mad_tip_ground_m = mad_tip_ground_m
        self.e_limit_wrist_kv_m = e_limit_wrist_kv_m
        self.alpha_dist = alpha_dist
        self.alpha_field = alpha_field
        self.max_tip_speed_m_s = max_tip_speed_m_s
        self.shell_margin_m = shell_margin_m
        self.enabled = enabled
        self.base_pos = np.array(ROBOT_BASE_POS, dtype=np.float64)

    def filter_velocity(
        self,
        v_des: np.ndarray,
        tip_pos: np.ndarray,
        wrist_pos: np.ndarray,
        metallic_keypoints: np.ndarray,
        target_phase: str,
        e_wrist_kv_m: float,
        e_wrist_grad: np.ndarray,
        circuit_state: Optional[CircuitState] = None,
        speed_limit_override: Optional[float] = None,
        metallic_capsules: Optional[Sequence[Tuple[str, np.ndarray, np.ndarray, float]]] = None,
    ) -> ShieldOutput:
        v_in = np.asarray(v_des, dtype=np.float64).reshape(3).copy()
        v_max = self.max_tip_speed_m_s if speed_limit_override is None else speed_limit_override
        spd = float(np.linalg.norm(v_in))
        if spd > v_max and spd > 1e-9:
            v_in *= v_max / spd

        # Check grid-triggered emergency E-STOP conditions
        if circuit_state is not None:
            if circuit_state.active_fault != FaultType.NONE:
                return ShieldOutput(np.zeros(3), True, float(np.linalg.norm(v_in)), -1.0, "fault", True, f"fault:{circuit_state.active_fault.value}")
            if circuit_state.relay_tripped or circuit_state.breaker_open:
                return ShieldOutput(np.zeros(3), True, float(np.linalg.norm(v_in)), -1.0, "relay", True, "relay_tripped")
            if circuit_state.boom_leakage_trip:
                return ShieldOutput(np.zeros(3), True, float(np.linalg.norm(v_in)), -1.0, "leakage", True, "boom_leakage_trip")

        if not self.enabled:
            # When shield is disabled: allow raw command at full speed (not capped by AI precision limit)
            v_raw = np.asarray(v_des, dtype=np.float64).reshape(3).copy()
            return ShieldOutput(v_raw, False, 0.0, 1.0, "disabled", False, "")

        constraints: List[Tuple[np.ndarray, float, str]] = []
        min_h = float("inf")

        # 1. CBF constraints for UR10e metallic outer shell (QCVN 25:2025/BCT Table 1.3: 0.60 m + discretization buffer)
        # Skip fixed base/pedestal capsules as they are stationary.
        eff_mad = self.mad_metal_m + self.shell_margin_m
        if metallic_capsules is not None:
            for cap_name, p0, p1, r_cap in metallic_capsules:
                if cap_name in ("base", "pedestal"):
                    continue
                d_pole, n_pole = segment_to_pole_surface(p0, p1)
                h_pole = (d_pole - r_cap) - eff_mad
                min_h = min(min_h, (d_pole - r_cap) - self.mad_metal_m)
                if h_pole < 0.45:
                    constraints.append((n_pole, -self.alpha_dist * h_pole, f"{cap_name}_pole"))
                for ob in self.obstacles:
                    d_raw, n = segment_segment_dist_and_normal(p0, p1, ob.p0, ob.p1)
                    h = (d_raw - ob.radius - r_cap) - eff_mad
                    min_h = min(min_h, (d_raw - ob.radius - r_cap) - self.mad_metal_m)
                    if h < 0.45:
                        constraints.append((n, -self.alpha_dist * h, f"{cap_name}_{ob.name}"))
        else:
            # Backward-compatible point-based check (when caller omits outer-shell capsules)
            for idx in range(1, len(metallic_keypoints)):
                pt = metallic_keypoints[idx]
                d_pole, n_pole = point_to_pole_surface(pt)
                h_pole = d_pole - self.mad_metal_m
                min_h = min(min_h, h_pole)
                if h_pole < 0.45:
                    constraints.append((n_pole, -self.alpha_dist * h_pole, f"metal{idx}_pole"))
                for ob in self.obstacles:
                    d_raw, _, n = point_to_segment_dist_and_normal(pt, ob.p0, ob.p1)
                    h = (d_raw - ob.radius) - self.mad_metal_m
                    min_h = min(min_h, h)
                    if h < 0.45:
                        constraints.append((n, -self.alpha_dist * h, f"metal{idx}_{ob.name}"))

        # 2. CBF constraints for insulated stick tip (only block NON-target phases and ground)
        d_pole_t, n_pole_t = point_to_pole_surface(tip_pos)
        h_pt = d_pole_t - self.mad_tip_ground_m
        min_h = min(min_h, h_pt)
        if h_pt < 0.35:
            constraints.append((n_pole_t, -self.alpha_dist * h_pt, "tip_pole"))
        for ob in self.obstacles:
            if ob.kind in ("phase", "fco_live") and ob.phase in PHASE_NAMES:
                if ob.phase == target_phase:
                    continue  # direct contact with target phase via insulated stick is permitted
                d_raw, _, n = point_to_segment_dist_and_normal(tip_pos, ob.p0, ob.p1)
                h = (d_raw - ob.radius) - self.mad_tip_other_m
                min_h = min(min_h, h)
                if h < 0.35:
                    constraints.append((n, -self.alpha_dist * h, f"tip_{ob.name}"))
            elif ob.kind == "ground":
                d_raw, _, n = point_to_segment_dist_and_normal(tip_pos, ob.p0, ob.p1)
                h = (d_raw - ob.radius) - self.mad_tip_ground_m
                min_h = min(min_h, h)
                if h < 0.35:
                    constraints.append((n, -self.alpha_dist * h, f"tip_{ob.name}"))

        # 3. Wrist RMS electric field constraint: h_E = E_limit - E_wrist >= 0
        # dh_E/dt = -grad(E)^T v >= -alpha_E * h_E
        h_e = self.e_limit_wrist_kv_m - e_wrist_kv_m
        g_norm = float(np.linalg.norm(e_wrist_grad))
        if h_e < 35.0 and g_norm > 1.0:
            constraints.append((-e_wrist_grad / g_norm, -self.alpha_field * (h_e / g_norm), "wrist_efield"))

        # 4. Safe wrist reach constraint for UR10e
        rel_w = wrist_pos - self.base_pos
        r_w = float(np.linalg.norm(rel_w))
        h_r = UR10E_SAFE_WRIST_REACH_M - r_w
        if h_r < 0.25 and r_w > 1e-6:
            constraints.append((-rel_w / r_w, -self.alpha_dist * h_r, "wrist_reach"))

        v_safe, active_name = _project_halfspaces(v_in, constraints)
        # Re-clamp speed after projection
        spd_s = float(np.linalg.norm(v_safe))
        if spd_s > v_max and spd_s > 1e-9:
            v_safe *= v_max / spd_s

        diff = float(np.linalg.norm(v_safe - v_in))
        return ShieldOutput(
            v_safe=v_safe,
            intervened=diff > 1e-3,
            intervention_mag_m_s=diff,
            min_barrier_h=min_h,
            active_constraint=active_name if diff > 1e-3 else "none",
            estop=False,
            estop_reason="",
        )


def _ref_tool_len() -> float:
    return TOOL_LENGTH_M
