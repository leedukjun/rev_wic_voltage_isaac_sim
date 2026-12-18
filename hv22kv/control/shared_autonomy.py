"""Shared Autonomy controller (5G Teleoperation + local AI + CBF + Smith predictor).

Supports 3 22 kV live-line tasks:
- `CLAMP_INSTALL`: Approach -> hook hotline clamp onto Phase C -> torque to 25 N.m -> safe retract.
- `FCO_OPEN`: Approach -> hook Phase C FCO pull-ring (15 deg) -> decisive pull open to 135 deg -> retract.
- `FCO_CLOSE`: Approach -> hook Phase C FCO pull-ring (135 deg) -> decisive push close to 15 deg -> retract.

Supports 3 control modes:
- `TELEOP_ONLY` (beta = 0): operator over network only (with/without CBF).
- `AUTONOMOUS_ONLY` (beta = 1): local AI/FSM on robot.
- `SHARED_AUTONOMY` (adaptive beta in [0.15, 0.92]): increases AI authority when:
  (a) entering precision zone near conductor/pull-ring,
  (b) 5G latency/packet loss increases,
  (c) approaching CBF electrical safety boundary.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Sequence, Tuple

import numpy as np

from hv22kv.constants import (
    BLIND_TRAVEL_BUDGET_M,
    CLAMP_TARGET_POS,
    CLAMP_TORQUE_NOMINAL_NM,
    FCO_ANGLE_CLOSED_RAD,
    FCO_ANGLE_OPEN_RAD,
    FCO_HINGE_X,
    FCO_HINGE_Z,
    FCO_PHASE_Y,
    FCO_TUBE_LEN_M,
    TOOL_AXIS_CLAMP,
    TOOL_AXIS_FCO,
    fco_ring_pos,
)
from hv22kv.control.safety_shield import ElectricalCBFSafetyShield, ShieldOutput
from hv22kv.electrical.circuit_grid import CircuitState
from hv22kv.network.channel_5g import LinkMetrics

# Matched proportional tracking gain & torque rate shared identically by the local rule-based FSM
# and the simulated human operator (eliminates artificial gain bias in teleop vs shared-autonomy tests).
MATCHED_TRACKING_GAIN_P = 2.6
MATCHED_TORQUE_RATE_NM_S = 16.0


class TaskType(str, Enum):
    CLAMP_INSTALL = "clamp_install"
    FCO_OPEN = "fco_open"
    FCO_CLOSE = "fco_close"


class ControlMode(str, Enum):
    TELEOP_ONLY = "teleop_only"
    AUTONOMOUS_ONLY = "autonomous_only"
    SHARED_AUTONOMY = "shared_autonomy"


@dataclass
class TaskTelemetry:
    time_s: float
    tip_pos: np.ndarray
    tool_axis: np.ndarray
    stage: str
    clamp_torque_nm: float
    fco_angle_rad: float
    target_waypoint: np.ndarray
    target_axis: np.ndarray


@dataclass
class HumanCommand:
    time_s: float
    v_human: np.ndarray
    torque_cmd_rate: float = 0.0
    override_stop: bool = False


@dataclass
class SharedAutonomyOutput:
    v_cmd: np.ndarray
    axis_cmd: np.ndarray
    v_human: np.ndarray
    v_ai: np.ndarray
    beta: float
    torque_cmd_rate: float
    fco_hooked: bool
    stage: str
    done: bool
    shield: ShieldOutput
    watchdog_hold: bool = False
    speed_cap_ratio: float = 1.0


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


class AutonomousTaskPlanner:
    """Finite state machine (FSM) for 2 groups of 22 kV tasks (with RL residual hook)."""

    def __init__(self, task: TaskType) -> None:
        self.task = task
        self.stage = "approach"
        self.done = False
        self.hooked = False
        self.clamp_target = np.array(CLAMP_TARGET_POS, dtype=np.float64)
        self.clamp_axis = _norm(np.array(TOOL_AXIS_CLAMP, dtype=np.float64))
        self.fco_axis = _norm(np.array(TOOL_AXIS_FCO, dtype=np.float64))
        self._fco_arc_angle = FCO_ANGLE_CLOSED_RAD if task == TaskType.FCO_OPEN else FCO_ANGLE_OPEN_RAD

    def reset(self) -> None:
        self.stage = "approach"
        self.done = False
        self.hooked = False
        self._fco_arc_angle = FCO_ANGLE_CLOSED_RAD if self.task == TaskType.FCO_OPEN else FCO_ANGLE_OPEN_RAD

    def safe_staging_point(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.task == TaskType.CLAMP_INSTALL:
            # Staging point 0.32 m from Phase C along -clamp_axis (tool0 clearance > 1.07 m)
            return self.clamp_target - 0.32 * self.clamp_axis, self.clamp_axis
        if self.task == TaskType.FCO_OPEN:
            ring = np.array(fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD))
            return ring + np.array([0.05, 0.20, -0.10]), self.fco_axis
        ring = np.array(fco_ring_pos("C", FCO_ANGLE_OPEN_RAD))
        # Offset outward (+Y) rather than deep downward (-Z) so the wrist stays well above the bucket rim
        return ring + np.array([0.00, 0.14, -0.05]), self.fco_axis

    def compute(
        self,
        tip_pos: np.ndarray,
        clamp_torque_nm: float,
        fco_angle_rad: float,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """Return (v_ai, waypoint, target_axis, torque_rate_nm_s, precision_dist_m, speed_limit)."""
        if self.task == TaskType.CLAMP_INSTALL:
            return self._step_clamp(tip_pos, clamp_torque_nm)
        return self._step_fco(tip_pos, fco_angle_rad, dt)

    def _step_clamp(
        self, tip_pos: np.ndarray, clamp_torque_nm: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        stage_pt, ax = self.safe_staging_point()
        pre_pt = self.clamp_target - 0.08 * ax
        torque_rate = 0.0
        spd_lim = 0.45

        if self.stage == "approach":
            wp = stage_pt
            if np.linalg.norm(tip_pos - wp) < 0.03:
                self.stage = "align"
        elif self.stage == "align":
            wp = pre_pt
            spd_lim = 0.22
            if np.linalg.norm(tip_pos - wp) < 0.015:
                self.stage = "engage"
        elif self.stage == "engage":
            wp = self.clamp_target
            spd_lim = 0.14
            if np.linalg.norm(tip_pos - wp) < 0.008:
                self.stage = "torque"
        elif self.stage == "torque":
            wp = self.clamp_target
            spd_lim = 0.08
            if np.linalg.norm(tip_pos - wp) < 0.012:
                torque_rate = MATCHED_TORQUE_RATE_NM_S
            if clamp_torque_nm >= CLAMP_TORQUE_NOMINAL_NM:
                self.stage = "retract"
        elif self.stage == "retract":
            wp = stage_pt
            spd_lim = 0.35
            if np.linalg.norm(tip_pos - wp) < 0.035:
                self.stage = "done"
                self.done = True
        else:
            wp = stage_pt
            spd_lim = 0.0

        err = wp - tip_pos
        v_ai = MATCHED_TRACKING_GAIN_P * err
        n = float(np.linalg.norm(v_ai))
        if n > spd_lim and n > 1e-9:
            v_ai *= spd_lim / n
        prec_dist = float(np.linalg.norm(tip_pos - self.clamp_target))
        return v_ai, wp, ax, torque_rate, prec_dist, spd_lim

    def _step_fco(
        self, tip_pos: np.ndarray, fco_angle_rad: float, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        opening = self.task == TaskType.FCO_OPEN
        start_ang = FCO_ANGLE_CLOSED_RAD if opening else FCO_ANGLE_OPEN_RAD
        end_ang = FCO_ANGLE_OPEN_RAD if opening else FCO_ANGLE_CLOSED_RAD
        ring_now = np.array(fco_ring_pos("C", fco_angle_rad), dtype=np.float64)
        ax = self.fco_axis
        stage_pt, _ = self.safe_staging_point()
        retract_pt = (
            np.array(fco_ring_pos("C", end_ang)) + np.array([0.00, 0.14, -0.05])
            if opening
            else np.array(fco_ring_pos("C", end_ang)) + np.array([0.05, 0.20, -0.10])
        )
        spd_lim = 0.45

        if self.stage == "approach":
            wp = stage_pt
            if np.linalg.norm(tip_pos - wp) < 0.03:
                self.stage = "hook"
        elif self.stage == "hook":
            wp = ring_now
            spd_lim = 0.20
            if np.linalg.norm(tip_pos - ring_now) < 0.018:
                self.hooked = True
                self._fco_arc_angle = fco_angle_rad
                self.stage = "actuate"
        elif self.stage == "actuate":
            # Advance reference smoothly with anti-windup (0.35 rad max lead lets matched gain 2.6 reach
            # nominal ~0.35 m/s arc speed while still halting reference advance during watchdog holds)
            direction = 1.0 if opening else -1.0
            self._fco_arc_angle += direction * 1.15 * dt
            if opening:
                self._fco_arc_angle = min(self._fco_arc_angle, fco_angle_rad + 0.35, end_ang)
            else:
                self._fco_arc_angle = max(self._fco_arc_angle, fco_angle_rad - 0.35, end_ang)
            wp = np.array(fco_ring_pos("C", self._fco_arc_angle), dtype=np.float64)
            spd_lim = 0.50
            if abs(fco_angle_rad - end_ang) < math.radians(1.5):
                self.hooked = False
                self.stage = "retract"
        elif self.stage == "retract":
            wp = retract_pt
            spd_lim = 0.40
            if np.linalg.norm(tip_pos - wp) < 0.035:
                self.stage = "done"
                self.done = True
        else:
            wp = retract_pt
            spd_lim = 0.0

        err = wp - tip_pos
        v_ai = MATCHED_TRACKING_GAIN_P * err
        n = float(np.linalg.norm(v_ai))
        if n > spd_lim and n > 1e-9:
            v_ai *= spd_lim / n
        prec_dist = float(np.linalg.norm(tip_pos - ring_now))
        return v_ai, wp, ax, 0.0, prec_dist, spd_lim


class NoisyHumanOperator:
    """Simulated remote operator observing delayed video/telemetry with human reaction time & tremor."""

    def __init__(
        self,
        gain_p: float = MATCHED_TRACKING_GAIN_P,
        tremor_std_m_s: float = 0.035,
        bias_drift_m_s: float = 0.02,
        reaction_time_s: float = 0.20,
        motor_tau_s: float = 0.06,
        seed: int = 123,
    ) -> None:
        self.gain_p = gain_p
        self.tremor_std = tremor_std_m_s
        self.bias_drift = bias_drift_m_s
        self.reaction_time_s = max(0.0, float(reaction_time_s))
        self.motor_tau_s = max(0.0, float(motor_tau_s))
        self.rng = np.random.default_rng(seed)
        self._bias = np.zeros(3, dtype=np.float64)
        self._rx_buf: Deque[Tuple[float, TaskTelemetry]] = deque()
        self._perceived: Optional[TaskTelemetry] = None
        self._v_filt = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self._bias = self.rng.normal(0.0, self.bias_drift, size=3)
        self._rx_buf.clear()
        self._perceived = None
        self._v_filt = np.zeros(3, dtype=np.float64)

    def compute_command(
        self,
        delayed_tel: Optional[TaskTelemetry],
        now_s: float,
        inject_slip_vec: Optional[np.ndarray] = None,
        dt: float = 0.01,
    ) -> HumanCommand:
        if delayed_tel is not None:
            if not self._rx_buf or self._rx_buf[-1][1].time_s != delayed_tel.time_s:
                self._rx_buf.append((now_s + self.reaction_time_s, delayed_tel))
        while self._rx_buf and self._rx_buf[0][0] <= now_s + 1e-9:
            _, self._perceived = self._rx_buf.popleft()
        if self._perceived is None:
            # No visual frame has finished passing human reaction delay yet -> wait safely
            return HumanCommand(time_s=now_s, v_human=np.zeros(3, dtype=np.float64))

        err = self._perceived.target_waypoint - self._perceived.tip_pos
        tremor = self.rng.normal(0.0, self.tremor_std, size=3)
        v_raw = self.gain_p * err + tremor + self._bias
        if inject_slip_vec is not None:
            v_raw = v_raw + inject_slip_vec
        if self.motor_tau_s > 1e-4:
            alpha = min(1.0, dt / self.motor_tau_s)
            self._v_filt = self._v_filt + alpha * (v_raw - self._v_filt)
            v = self._v_filt.copy()
        else:
            v = v_raw
        n = float(np.linalg.norm(v))
        if n > 0.65:
            v *= 0.65 / n
        torque_rate = MATCHED_TORQUE_RATE_NM_S if self._perceived.stage == "torque" else 0.0
        return HumanCommand(time_s=now_s, v_human=v, torque_cmd_rate=torque_rate)


class SharedAutonomyController:
    """Blends remote operator command + local rule-based FSM assist + outer-shell CBF safety shield.

    Note: The active local assist is a deterministic rule-based FSM with matched proportional gain
    (no learned PPO policy is loaded). When remote link latency rises, translational speed is derated
    to keep unobserved blind travel bounded; when the link or video watchdog trips, motion halts (0 m/s).
    """

    def __init__(
        self,
        task: TaskType,
        mode: ControlMode,
        shield: ElectricalCBFSafetyShield,
        blind_travel_budget_m: float = BLIND_TRAVEL_BUDGET_M,
    ) -> None:
        self.task = task
        self.mode = mode
        self.shield = shield
        self.blind_travel_budget_m = float(blind_travel_budget_m)
        self.planner = AutonomousTaskPlanner(task)
        self._last_min_h = 0.5

    def reset(self) -> None:
        self.planner.reset()
        self._last_min_h = 0.5

    def _compute_beta(
        self,
        v_human: np.ndarray,
        v_ai: np.ndarray,
        prec_dist_m: float,
        min_barrier_h: float,
    ) -> float:
        if self.mode == ControlMode.TELEOP_ONLY:
            return 0.0
        if self.mode == ControlMode.AUTONOMOUS_ONLY:
            return 1.0

        # Driven strictly by precision-zone alignment and CBF proximity — NOT by network latency
        # (so degraded networks never receive extra autonomous authority to bypass latency limits).
        nh = float(np.linalg.norm(v_human))
        na = float(np.linalg.norm(v_ai))
        align = float(np.dot(v_human, v_ai) / (nh * na + 1e-6)) if (nh > 1e-3 and na > 1e-3) else 0.5
        prox = float(np.clip(1.0 - prec_dist_m / 0.25, 0.0, 1.0))
        b_intent = 0.15 + 0.40 * prox * float(np.clip(0.5 + 0.5 * align, 0.2, 1.0))
        b_safe = float(np.clip((0.18 - min_barrier_h) / 0.18, 0.0, 0.20))
        return float(np.clip(b_intent + b_safe, 0.15, 0.70))

    def step(
        self,
        tip_pos: np.ndarray,
        wrist_pos: np.ndarray,
        metallic_keypoints: np.ndarray,
        clamp_torque_nm: float,
        fco_angle_rad: float,
        e_wrist_kv_m: float,
        e_wrist_grad: np.ndarray,
        circuit_state: CircuitState,
        link_metrics: LinkMetrics,
        human_cmd: Optional[HumanCommand],
        watchdog_active: bool,
        dt: float,
        rl_residual_v: Optional[np.ndarray] = None,
        metallic_capsules: Optional[Sequence[Tuple[str, np.ndarray, np.ndarray, float]]] = None,
    ) -> Tuple[SharedAutonomyOutput, np.ndarray]:
        v_ai, wp, ax_cmd, tq_ai, prec_dist, spd_lim = self.planner.compute(
            tip_pos, clamp_torque_nm, fco_angle_rad, dt
        )
        if rl_residual_v is not None:
            v_ai = v_ai + rl_residual_v

        is_remote = self.mode != ControlMode.AUTONOMOUS_ONLY
        link_lost = bool(watchdog_active or link_metrics.watchdog_active)
        waiting_first_cmd = is_remote and (human_cmd is None)
        operator_stop = is_remote and (human_cmd is not None and human_cmd.override_stop)

        if is_remote and (link_lost or waiting_first_cmd or operator_stop):
            # Fail-safe hold: stop all motion & torquing on signal/video loss (never keep running blindly!)
            v_h = np.zeros(3, dtype=np.float64)
            v_blend = np.zeros(3, dtype=np.float64)
            tq_rate = 0.0
            beta = 0.0
            eff_spd_lim = 0.0
            speed_cap_ratio = 0.0
            watchdog_hold = link_lost or operator_stop
        else:
            if human_cmd is None:
                v_h = np.zeros(3, dtype=np.float64)
                tq_h = 0.0
            else:
                v_h = human_cmd.v_human
                tq_h = human_cmd.torque_cmd_rate
            beta = self._compute_beta(v_h, v_ai, prec_dist, self._last_min_h)
            v_blend = (1.0 - beta) * v_h + beta * v_ai
            tq_rate = (1.0 - beta) * tq_h + beta * tq_ai
            watchdog_hold = False

            # Latency-based speed derating for remote modes: keep blind travel v * loop_delay <= budget
            if is_remote and self.blind_travel_budget_m > 0.0:
                loop_delay_s = max(0.0, float(link_metrics.effective_loop_delay_ms)) * 1e-3
                if loop_delay_s > 1e-3:
                    v_net_cap = max(0.04, self.blind_travel_budget_m / loop_delay_s)
                    eff_spd_lim = min(spd_lim, v_net_cap)
                else:
                    eff_spd_lim = spd_lim
            else:
                eff_spd_lim = spd_lim
            speed_cap_ratio = (eff_spd_lim / spd_lim) if spd_lim > 1e-6 else 1.0
            if self.shield.enabled:
                vn = float(np.linalg.norm(v_blend))
                if vn > eff_spd_lim and vn > 1e-9:
                    v_blend = v_blend * (eff_spd_lim / vn)

        shield_out = self.shield.filter_velocity(
            v_blend,
            tip_pos,
            wrist_pos,
            metallic_keypoints,
            "C",
            e_wrist_kv_m,
            e_wrist_grad,
            circuit_state,
            speed_limit_override=eff_spd_lim,
            metallic_capsules=metallic_capsules,
        )
        self._last_min_h = shield_out.min_barrier_h
        out = SharedAutonomyOutput(
            v_cmd=np.zeros(3, dtype=np.float64) if watchdog_hold else shield_out.v_safe,
            axis_cmd=ax_cmd,
            v_human=v_h,
            v_ai=v_ai,
            beta=beta,
            torque_cmd_rate=0.0 if (shield_out.estop or watchdog_hold) else tq_rate,
            fco_hooked=self.planner.hooked,
            stage=self.planner.stage,
            done=self.planner.done,
            shield=shield_out,
            watchdog_hold=watchdog_hold,
            speed_cap_ratio=speed_cap_ratio,
        )
        return out, wp


def project_tip_to_fco_angle(tip_pos: np.ndarray, current_angle_rad: float) -> float:
    """Compute Phase C FCO tube angle (rad) while stick tip is hooked into pull-ring."""
    dx = float(tip_pos[0] - FCO_HINGE_X)
    dz = float(tip_pos[2] - FCO_HINGE_Z)
    ang = math.atan2(dx, dz)
    # Clamp within mechanical limits [15 deg, 135 deg]
    return float(np.clip(ang, FCO_ANGLE_CLOSED_RAD, FCO_ANGLE_OPEN_RAD))


def _ref_fco_dims() -> Tuple[float, float]:
    return FCO_PHASE_Y["C"], FCO_TUBE_LEN_M
