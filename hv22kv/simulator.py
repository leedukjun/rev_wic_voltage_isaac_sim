"""Closed-loop co-simulation engine (100 Hz CPU) coupling all four 22 kV physics layers.

Used for:
- Verifying Shared Autonomy, CBF, and electrical/5G solvers locally (zero cloud cost).
- Running comparative benchmarks (Ideal vs 5G URLLC vs 5G eMBB vs 4G LTE) and (Teleop vs Auto vs Shared).
- Producing telemetry (.csv/.json) and cross-checking directly against Isaac Lab GPU on Brev.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from hv22kv.constants import (
    BOOM_INSULATION_DRY_OHM,
    CLAMP_MASS_KG,
    CLAMP_TARGET_POS,
    CLAMP_TORQUE_NOMINAL_NM,
    FCO_ANGLE_CLOSED_RAD,
    FCO_ANGLE_OPEN_RAD,
    FLASHOVER_HARD_GAP_M,
    LOCAL_CO_SIM_DT,
    MAD_QCVN_22KV_M,
    MAD_QCVN_NO_BARRIER_22KV_M,
    ROBOT_BASE_POS,
    TOOL_LENGTH_M,
    UR10E_EFFORT_LIMITS_NM,
    UR10E_VEL_LIMITS_RAD_S,
    fco_ring_pos,
)
from hv22kv.control.kinematics import (
    UR10E_ELBOW_SAFE_MAX_DEG,
    estimate_gravity_torques_nm,
    evaluate_self_and_bucket_clearance,
    select_safe_ik_branch,
    solve_ik_tip_and_axis,
    ur10e_fk,
    ur10e_metallic_capsules,
    ur10e_physical_capsules,
)
from hv22kv.control.safety_shield import ElectricalCBFSafetyShield
from hv22kv.control.shared_autonomy import (
    ControlMode,
    NoisyHumanOperator,
    SharedAutonomyController,
    TaskTelemetry,
    TaskType,
    project_tip_to_fco_angle,
)
from hv22kv.electrical.circuit_grid import CircuitInput, FaultType, Feeder22kVSimulator
from hv22kv.electrical.electric_field import FieldMap3D, flashover_probability
from hv22kv.electrical.surrogate import FieldEnhancementSurrogate
from hv22kv.geometry import (
    build_pole_obstacles,
    evaluate_capsule_clearances,
    evaluate_clearances,
    tip_phase_distances,
)
from hv22kv.network.channel_5g import BidirectionalLink, NetworkProfileName


@dataclass
class EpisodeConfig:
    task: TaskType = TaskType.CLAMP_INSTALL
    mode: ControlMode = ControlMode.SHARED_AUTONOMY
    network: NetworkProfileName = NetworkProfileName.NR_5G_EMBB_RURAL
    shield_enabled: bool = True
    dt: float = LOCAL_CO_SIM_DT
    max_duration_s: float = 30.0
    seed: int = 42
    human_tremor_m_s: float = 0.035
    human_bias_m_s: float = 0.015
    human_reaction_time_s: float = 0.20
    enable_video_stream: bool = True
    video_fps: float = 30.0
    video_codec_delay_ms: float = 25.0
    boom_insulation_ohm: float = BOOM_INSULATION_DRY_OHM
    slip_window_s: Optional[Tuple[float, float]] = None
    slip_vec_m_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    blackout_window_s: Optional[Tuple[float, float]] = None
    sionna_lut_path: Optional[str] = None


@dataclass
class EpisodeResult:
    config: EpisodeConfig
    success: bool
    duration_s: float
    estop_triggered: bool
    estop_reason: str
    fault_type: str
    min_wrist_phase_dist_m: float
    min_metal_phase_dist_m: float         # Outer metallic shell (UR10e capsules) -> energized phase/FCO
    min_metal_center_phase_dist_m: float  # Joint-center distance (reported for reference vs outer shell)
    min_metal_ground_dist_m: float        # Outer metallic shell -> pole/crossarms
    mad_violation_steps: int              # Steps with outer shell < MAD_QCVN_22KV_M (0.60 m, Table 1.3)
    mad_1m_violation_steps: int           # Steps with outer shell < 1.00 m (Table 1.1 no-barrier reference)
    self_collision_steps: int             # Steps with physical self/pedestal/bucket penetration (< 0)
    min_self_bucket_clr_m: float
    max_e_wrist_kv_m: float
    max_e_tip_kv_m: float
    max_flashover_prob: float
    max_i_phase_a: float
    max_i_boom_leakage_ua: float
    clamp_arc_energy_j: float
    fco_arc_energy_j: float
    fco_arc_duration_s: float
    incident_energy_cal_cm2: float
    mean_rtt_ms: float
    max_rtt_ms: float
    mean_video_age_ms: float
    mean_loop_delay_ms: float
    packet_loss_rate: float
    watchdog_hold_steps: int
    mean_speed_cap_ratio: float
    mean_beta: float
    cbf_interventions: int
    max_joint_torque_ratio: float
    final_clamp_torque_nm: float
    final_fco_angle_deg: float
    mean_tracking_err_m: float
    history: Dict[str, List[float]] = field(default_factory=dict)
    stages: List[str] = field(default_factory=list)

    def summary_dict(self) -> Dict[str, object]:
        return {
            "task": self.config.task.value,
            "mode": self.config.mode.value,
            "network": self.config.network.value,
            "shield": self.config.shield_enabled,
            "success": self.success,
            "duration_s": round(self.duration_s, 3),
            "estop": self.estop_triggered,
            "estop_reason": self.estop_reason,
            "fault": self.fault_type,
            "min_wrist_phase_m": round(self.min_wrist_phase_dist_m, 4),
            "min_metal_phase_m": round(self.min_metal_phase_dist_m, 4),
            "min_metal_center_phase_m": round(self.min_metal_center_phase_dist_m, 4),
            "min_metal_ground_m": round(self.min_metal_ground_dist_m, 4),
            "mad_violation_steps": self.mad_violation_steps,
            "mad_1m_violation_steps": self.mad_1m_violation_steps,
            "pass_qcvn_t1_1_1m": self.mad_1m_violation_steps == 0,
            "self_collision_steps": self.self_collision_steps,
            "min_self_bucket_clr_m": round(self.min_self_bucket_clr_m, 4),
            "max_e_wrist_kv_m": round(self.max_e_wrist_kv_m, 2),
            "max_e_tip_kv_m": round(self.max_e_tip_kv_m, 2),
            "max_flashover_prob": round(self.max_flashover_prob, 5),
            "max_i_phase_a": round(self.max_i_phase_a, 2),
            "max_leakage_ua": round(self.max_i_boom_leakage_ua, 2),
            "clamp_arc_j": round(self.clamp_arc_energy_j, 3),
            "fco_arc_j": round(self.fco_arc_energy_j, 3),
            "fco_arc_ms": round(self.fco_arc_duration_s * 1e3, 1),
            "incident_cal_cm2": round(self.incident_energy_cal_cm2, 4),
            "mean_rtt_ms": round(self.mean_rtt_ms, 2),
            "max_rtt_ms": round(self.max_rtt_ms, 2),
            "mean_video_age_ms": round(self.mean_video_age_ms, 2),
            "mean_loop_delay_ms": round(self.mean_loop_delay_ms, 2),
            "loss_pct": round(self.packet_loss_rate * 100.0, 3),
            "watchdog_hold_steps": self.watchdog_hold_steps,
            "mean_speed_cap_ratio": round(self.mean_speed_cap_ratio, 3),
            "mean_beta": round(self.mean_beta, 3),
            "cbf_interventions": self.cbf_interventions,
            "max_torque_ratio": round(self.max_joint_torque_ratio, 3),
            "final_clamp_nm": round(self.final_clamp_torque_nm, 2),
            "final_fco_deg": round(self.final_fco_angle_deg, 1),
            "mean_track_err_mm": round(self.mean_tracking_err_m * 1e3, 2),
        }


def run_episode(
    cfg: EpisodeConfig,
    field_map: FieldMap3D,
    record_history: bool = True,
) -> EpisodeResult:
    obstacles = build_pole_obstacles()
    surrogate = FieldEnhancementSurrogate()
    circuit = Feeder22kVSimulator(fco_initially_closed=(cfg.task != TaskType.FCO_CLOSE))
    link = BidirectionalLink(cfg.network, seed=cfg.seed, sionna_lut_path=cfg.sionna_lut_path)
    shield = ElectricalCBFSafetyShield(obstacles=obstacles, enabled=cfg.shield_enabled)
    ctrl = SharedAutonomyController(task=cfg.task, mode=cfg.mode, shield=shield)
    human = NoisyHumanOperator(
        tremor_std_m_s=cfg.human_tremor_m_s,
        bias_drift_m_s=cfg.human_bias_m_s,
        reaction_time_s=cfg.human_reaction_time_s,
        seed=cfg.seed + 7,
    )
    human.reset()

    # Initialize at safe staging point (clear of target point, avoiding UR10e shoulder singularity)
    stage_pt, init_axis = ctrl.planner.safe_staging_point()
    if cfg.task == TaskType.FCO_OPEN:
        start_tip = stage_pt + np.array([0.02, 0.06, -0.04])
        probe_wps = [
            start_tip,
            stage_pt,
            np.array(fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD), dtype=np.float64),
            np.array(fco_ring_pos("C", math.radians(75.0)), dtype=np.float64),
            np.array(fco_ring_pos("C", FCO_ANGLE_OPEN_RAD), dtype=np.float64),
            np.array(fco_ring_pos("C", FCO_ANGLE_OPEN_RAD), dtype=np.float64) + np.array([0.00, 0.14, -0.05]),
        ]
    elif cfg.task == TaskType.FCO_CLOSE:
        start_tip = stage_pt + np.array([0.0, 0.04, -0.02])
        probe_wps = [
            start_tip,
            stage_pt,
            np.array(fco_ring_pos("C", FCO_ANGLE_OPEN_RAD), dtype=np.float64),
            np.array(fco_ring_pos("C", math.radians(75.0)), dtype=np.float64),
            np.array(fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD), dtype=np.float64),
            np.array(fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD), dtype=np.float64) + np.array([0.05, 0.20, -0.10]),
        ]
    else:
        start_tip = stage_pt - 0.12 * init_axis
        probe_wps = [start_tip, stage_pt, np.array(CLAMP_TARGET_POS, dtype=np.float64)]
    # Select a collision-free, elbow-up IK branch verified across the entire task sweep (not only MAD!)
    q = select_safe_ik_branch(probe_wps, init_axis, obstacles=obstacles, base_pos=ROBOT_BASE_POS, tool_length=TOOL_LENGTH_M)
    q_ref = q.copy()

    clamp_target = np.array(CLAMP_TARGET_POS, dtype=np.float64)
    clamp_torque = 0.0
    fco_angle = FCO_ANGLE_OPEN_RAD if cfg.task == TaskType.FCO_CLOSE else FCO_ANGLE_CLOSED_RAD
    fco_omega = 0.0
    tip_cmd = ur10e_fk(q).tool_tip_w.copy()
    vel_lim = np.array(UR10E_VEL_LIMITS_RAD_S, dtype=np.float64)
    eff_lim = np.array(UR10E_EFFORT_LIMITS_NM, dtype=np.float64)

    hist_keys = [
        "t", "q0", "q1", "q2", "q3", "q4", "q5",
        "tip_x", "tip_y", "tip_z", "wrist_x", "wrist_y", "wrist_z",
        "min_metal_phase_m", "min_metal_ground_m", "e_wrist_kv_m", "e_tip_kv_m",
        "i_phase_c_a", "i_clamp_a", "i_fco_a", "v_phase_c_kv", "i_leak_ua",
        "rtt_ms", "video_age_ms", "snr_db", "beta", "speed_cap_ratio", "watchdog_hold",
        "cbf_mag", "clamp_nm", "fco_deg",
        "clamp_arc_j", "fco_arc_j", "clamp_arcing", "fco_arcing", "cbf_active", "track_err_m",
    ]
    hist: Dict[str, List[float]] = {k: [] for k in hist_keys}
    stages: List[str] = []

    min_wrist_phase = float("inf")
    min_metal_phase = float("inf")
    min_metal_center_phase = float("inf")
    min_metal_ground = float("inf")
    min_self_clr = float("inf")
    mad_viol_steps = 0
    mad_1m_viol_steps = 0
    self_coll_steps = 0
    watchdog_hold_steps = 0
    max_e_wrist = 0.0
    max_e_tip = 0.0
    max_fo_prob = 0.0
    max_i_phase = 0.0
    max_leak = 0.0
    rtt_samples: List[float] = []
    vid_age_samples: List[float] = []
    loop_delay_samples: List[float] = []
    spd_cap_samples: List[float] = []
    beta_samples: List[float] = []
    err_samples: List[float] = []
    cbf_count = 0
    max_tau_ratio = 0.0
    estop = False
    estop_reason = ""
    fault_type = FaultType.NONE

    n_steps = int(round(cfg.max_duration_s / cfg.dt))
    now_s = 0.0
    video_period_s = 1.0 / max(cfg.video_fps, 1.0)
    next_video_s = 0.0
    video_frame_idx = 0
    caps_cached = None
    sc_cached = None

    for _ in range(n_steps):
        if cfg.blackout_window_s is not None:
            link.set_blackout(cfg.blackout_window_s[0] <= now_s <= cfg.blackout_window_s[1])
        else:
            link.set_blackout(False)

        fk = ur10e_fk(q, base_pos=ROBOT_BASE_POS, tool_length=TOOL_LENGTH_M)
        caps_now = caps_cached if caps_cached is not None else ur10e_physical_capsules(q, base_pos=ROBOT_BASE_POS)
        sc_now = sc_cached if sc_cached is not None else evaluate_self_and_bucket_clearance(q, caps=caps_now)
        metal_caps = ur10e_metallic_capsules(q, base_pos=ROBOT_BASE_POS, caps=caps_now)
        clr = evaluate_capsule_clearances(metal_caps, target_phase="C", obstacles=obstacles)
        clr_center = evaluate_clearances(fk.metallic_keypoints_w, target_phase="C", obstacles=obstacles)
        d_wrist_phases, _ = tip_phase_distances(fk.wrist_pos_w, obstacles=obstacles)
        d_tip_phases, d_tip_gnd = tip_phase_distances(fk.tool_tip_w, obstacles=obstacles)
        d_wrist_min_ph = min(d_wrist_phases.values())

        # Background electric field + metallic enhancement factor
        e_bg_w = float(field_map.query_e_rms(fk.wrist_pos_w))
        e_grad_w = field_map.query_e_grad(fk.wrist_pos_w)
        e_wrist = surrogate.predict_wrist_e_max(e_bg_w, d_wrist_min_ph)
        e_bg_t = float(field_map.query_e_rms(fk.tool_tip_w))
        e_tip = surrogate.predict_tip_e_max(e_bg_t, min(d_tip_phases.values()))

        # Flashover probability at the metallic wrist (nearest phase)
        fo_prob = flashover_probability(d_wrist_min_ph, e_local_rms_kv_m=e_wrist)

        # Physical short-circuit fault detection (if shield is disabled or severe hand slip occurs)
        step_fault = FaultType.NONE
        other_tip_min = min(d_tip_phases["A"], d_tip_phases["B"])
        if clr.min_any_phase_dist_m < FLASHOVER_HARD_GAP_M and clr.min_ground_dist_m < FLASHOVER_HARD_GAP_M:
            step_fault = FaultType.SLG_C
        elif clr.min_any_phase_dist_m < FLASHOVER_HARD_GAP_M:
            step_fault = FaultType.SLG_C
        elif d_tip_phases["C"] < 0.03 and (other_tip_min < 0.03):
            step_fault = FaultType.LL_BC
        elif d_tip_phases["C"] < 0.03 and d_tip_gnd < 0.03:
            step_fault = FaultType.SLG_C
        if step_fault != FaultType.NONE:
            fault_type = step_fault

        # Update 22 kV electrical circuit
        clamp_gap = float(np.linalg.norm(fk.tool_tip_w - clamp_target)) if cfg.task == TaskType.CLAMP_INSTALL else 1.0
        touching_live = (d_tip_phases["C"] < 0.03) or (
            cfg.task in (TaskType.FCO_OPEN, TaskType.FCO_CLOSE)
            and float(np.linalg.norm(fk.tool_tip_w - np.array(fco_ring_pos("C", fco_angle)))) < 0.035
        )
        c_state = circuit.step(
            CircuitInput(
                dt=cfg.dt,
                clamp_gap_m=clamp_gap if clamp_torque < 0.1 else 0.0,
                clamp_torque_nm=clamp_torque,
                clamp_connected_load=(cfg.task == TaskType.CLAMP_INSTALL),
                fco_angle_rad=fco_angle,
                fco_omega_rad_s=fco_omega,
                fault_type=step_fault,
                fault_resistance_ohm=1.5,
                boom_insulation_ohm=cfg.boom_insulation_ohm,
                tool_touching_live=touching_live,
            )
        )

        # Safety statistics (outer metallic shell surface, per QCVN 25:2025/BCT)
        min_wrist_phase = min(min_wrist_phase, d_wrist_min_ph)
        min_metal_phase = min(min_metal_phase, clr.min_any_phase_dist_m)
        min_metal_center_phase = min(min_metal_center_phase, clr_center.min_any_phase_dist_m)
        min_metal_ground = min(min_metal_ground, clr.min_ground_dist_m)
        min_self_clr = min(min_self_clr, sc_now.min_clearance_m)
        if clr.min_any_phase_dist_m < MAD_QCVN_22KV_M or clr.min_ground_dist_m < MAD_QCVN_22KV_M:
            mad_viol_steps += 1
        if clr.min_any_phase_dist_m < MAD_QCVN_NO_BARRIER_22KV_M or clr.min_ground_dist_m < MAD_QCVN_NO_BARRIER_22KV_M:
            mad_1m_viol_steps += 1
        if sc_now.min_clearance_m < 0.0:
            self_coll_steps += 1
        max_e_wrist = max(max_e_wrist, e_wrist)
        max_e_tip = max(max_e_tip, e_tip)
        max_fo_prob = max(max_fo_prob, fo_prob)
        max_i_phase = max(max_i_phase, max(c_state.i_phase_rms_a))
        max_leak = max(max_leak, c_state.i_boom_leakage_ua)

        # Retrieve current waypoint to send to operator over 5G Uplink
        _, wp_now, ax_now, _, _, _ = ctrl.planner.compute(fk.tool_tip_w, clamp_torque, fco_angle, 0.0)
        tel = TaskTelemetry(
            time_s=now_s,
            tip_pos=fk.tool_tip_w.copy(),
            tool_axis=fk.tool_axis_w.copy(),
            stage=ctrl.planner.stage,
            clamp_torque_nm=clamp_torque,
            fco_angle_rad=fco_angle,
            target_waypoint=wp_now.copy(),
            target_axis=ax_now.copy(),
        )
        e_emi = max(e_wrist, 0.1 * e_tip)
        link.send_telemetry(now_s, tel, e_max_kv_m=e_emi, payload_bytes=256)
        link.recv_telemetry(now_s)
        if cfg.enable_video_stream:
            if now_s + 1e-9 >= next_video_s:
                is_key = (video_frame_idx % int(max(1, round(cfg.video_fps)))) == 0
                codec_ms = 0.0 if cfg.network == NetworkProfileName.IDEAL else cfg.video_codec_delay_ms
                link.send_video_frame(now_s, tel, e_max_kv_m=e_emi, is_keyframe=is_key, codec_delay_ms=codec_ms)
                video_frame_idx += 1
                next_video_s += video_period_s
            delayed_tel, _ = link.recv_video_frame(now_s)
        else:
            delayed_tel = link.recv_telemetry(now_s)

        slip = None
        if cfg.slip_window_s is not None and cfg.slip_window_s[0] <= now_s <= cfg.slip_window_s[1]:
            slip = np.array(cfg.slip_vec_m_s, dtype=np.float64)
        h_cmd_sent = human.compute_command(delayed_tel, now_s, inject_slip_vec=slip, dt=cfg.dt)
        link.send_command(now_s, h_cmd_sent, e_max_kv_m=e_emi)
        h_cmd_recv, watchdog = link.recv_command(now_s)

        # Shared Autonomy + outer-shell CBF control step
        out, wp = ctrl.step(
            tip_pos=fk.tool_tip_w,
            wrist_pos=fk.wrist_pos_w,
            metallic_keypoints=fk.metallic_keypoints_w,
            clamp_torque_nm=clamp_torque,
            fco_angle_rad=fco_angle,
            e_wrist_kv_m=e_wrist,
            e_wrist_grad=e_grad_w,
            circuit_state=c_state,
            link_metrics=link.metrics,
            human_cmd=h_cmd_recv,
            watchdog_active=watchdog,
            dt=cfg.dt,
            metallic_capsules=metal_caps,
        )

        track_err = float(np.linalg.norm(fk.tool_tip_w - wp))
        rtt_samples.append(link.metrics.rtt_ms)
        vid_age_samples.append(link.metrics.video_age_ms)
        loop_delay_samples.append(link.metrics.effective_loop_delay_ms)
        spd_cap_samples.append(out.speed_cap_ratio)
        beta_samples.append(out.beta)
        err_samples.append(track_err)
        if out.watchdog_hold:
            watchdog_hold_steps += 1
        if out.shield.intervened:
            cbf_count += 1

        if record_history:
            hist["t"].append(now_s)
            for j in range(6):
                hist[f"q{j}"].append(float(q[j]))
            hist["tip_x"].append(float(fk.tool_tip_w[0]))
            hist["tip_y"].append(float(fk.tool_tip_w[1]))
            hist["tip_z"].append(float(fk.tool_tip_w[2]))
            hist["wrist_x"].append(float(fk.wrist_pos_w[0]))
            hist["wrist_y"].append(float(fk.wrist_pos_w[1]))
            hist["wrist_z"].append(float(fk.wrist_pos_w[2]))
            hist["min_metal_phase_m"].append(clr.min_any_phase_dist_m)
            hist["min_metal_ground_m"].append(clr.min_ground_dist_m)
            hist["e_wrist_kv_m"].append(e_wrist)
            hist["e_tip_kv_m"].append(e_tip)
            hist["i_phase_c_a"].append(c_state.i_phase_rms_a[2])
            hist["i_clamp_a"].append(c_state.i_clamp_a)
            hist["i_fco_a"].append(c_state.i_fco_a)
            hist["v_phase_c_kv"].append(c_state.v_phase_rms_kv[2])
            hist["i_leak_ua"].append(c_state.i_boom_leakage_ua)
            hist["rtt_ms"].append(link.metrics.rtt_ms)
            hist["video_age_ms"].append(link.metrics.video_age_ms)
            hist["snr_db"].append(link.metrics.snr_eff_db)
            hist["beta"].append(out.beta)
            hist["speed_cap_ratio"].append(out.speed_cap_ratio)
            hist["watchdog_hold"].append(1.0 if out.watchdog_hold else 0.0)
            hist["cbf_mag"].append(out.shield.intervention_mag_m_s)
            hist["clamp_nm"].append(clamp_torque)
            hist["fco_deg"].append(math.degrees(fco_angle))
            hist["clamp_arc_j"].append(c_state.clamp_arc_energy_j)
            hist["fco_arc_j"].append(c_state.fco_arc_energy_j)
            hist["clamp_arcing"].append(1.0 if c_state.clamp_arcing else 0.0)
            hist["fco_arcing"].append(1.0 if c_state.fco_state.value == "arcing" else 0.0)
            hist["cbf_active"].append(1.0 if out.shield.intervened else 0.0)
            hist["track_err_m"].append(track_err)
            stages.append(out.stage)

        if out.shield.estop:
            estop = True
            estop_reason = out.shield.estop_reason
            break
        if out.done:
            break

        # Accumulate target TCP waypoint (prevents IK deadband for small v_cmd) with anti-windup
        if out.watchdog_hold or float(np.linalg.norm(out.v_cmd)) < 1e-9:
            tip_cmd = fk.tool_tip_w.copy()
        elif out.shield.intervened:
            tip_cmd = fk.tool_tip_w + out.v_cmd * cfg.dt
        else:
            tip_cmd = tip_cmd + out.v_cmd * cfg.dt
            lead = tip_cmd - fk.tool_tip_w
            lead_n = float(np.linalg.norm(lead))
            if lead_n > 0.04:
                tip_cmd = fk.tool_tip_w + lead * (0.04 / lead_n)
        q_des, _, _ = solve_ik_tip_and_axis(
            tip_cmd,
            out.axis_cmd,
            q_init=q,
            max_iters=12,
            tol_pos_m=8e-5,
            tol_axis=2e-3,
            damping=0.02,
            q_ref=q_ref,
            null_gain=0.015,
        )
        dq = np.clip((q_des - q) / cfg.dt, -vel_lim, vel_lim)
        # Physical self/pedestal/bucket collision & elbow-fold guard (always active: links cannot interpenetrate).
        # When electrical shield is enabled and near the MAD boundary, also veto any discrete step that enters < MAD.
        near_mad = cfg.shield_enabled and (
            clr.min_any_phase_dist_m < MAD_QCVN_22KV_M + 0.06 or clr.min_ground_dist_m < MAD_QCVN_22KV_M + 0.06
        )

        def _step_ok(q_cand: np.ndarray, caps_c, sc_c) -> bool:
            if sc_c.min_clearance_m < 0.008 or sc_c.elbow_abs_deg > UR10E_ELBOW_SAFE_MAX_DEG + 3.0 or sc_c.elbow_z_m < ROBOT_BASE_POS[2]:
                return False
            if near_mad:
                mc = ur10e_metallic_capsules(q_cand, base_pos=ROBOT_BASE_POS, caps=caps_c)
                cc = evaluate_capsule_clearances(mc, target_phase="C", obstacles=obstacles)
                cur_min = min(clr.min_any_phase_dist_m, clr.min_ground_dist_m)
                new_min = min(cc.min_any_phase_dist_m, cc.min_ground_dist_m)
                if new_min < MAD_QCVN_22KV_M + 0.002 and new_min < cur_min - 1e-5:
                    return False
            return True

        q_next = q + dq * cfg.dt
        caps_next = ur10e_physical_capsules(q_next, base_pos=ROBOT_BASE_POS)
        sc_next = evaluate_self_and_bucket_clearance(q_next, caps=caps_next)
        if not _step_ok(q_next, caps_next, sc_next):
            for alpha in (0.5, 0.25, 0.1, 0.0):
                q_try = q + (alpha * dq) * cfg.dt
                if alpha == 0.0:
                    q_next, caps_next, sc_next = q_try, caps_now, sc_now
                    break
                caps_try = ur10e_physical_capsules(q_try, base_pos=ROBOT_BASE_POS)
                sc_try = evaluate_self_and_bucket_clearance(q_try, caps=caps_try)
                if _step_ok(q_try, caps_try, sc_try):
                    q_next, caps_next, sc_next = q_try, caps_try, sc_try
                    break
        q = q_next
        caps_cached = caps_next
        sc_cached = sc_next

        payload = CLAMP_MASS_KG if (cfg.task == TaskType.CLAMP_INSTALL and ctrl.planner.stage != "retract") else 0.0
        tau = estimate_gravity_torques_nm(q, payload_mass_kg=payload)
        if cfg.task == TaskType.CLAMP_INSTALL and ctrl.planner.stage == "torque":
            tau[5] += clamp_torque
        max_tau_ratio = max(max_tau_ratio, float(np.max(np.abs(tau) / eff_lim)))

        # Update task mechanism (hot-line clamp / FCO fuse tube)
        if cfg.task == TaskType.CLAMP_INSTALL and ctrl.planner.stage == "torque":
            clamp_torque = float(np.clip(clamp_torque + out.torque_cmd_rate * cfg.dt, 0.0, CLAMP_TORQUE_NOMINAL_NM))
        elif cfg.task in (TaskType.FCO_OPEN, TaskType.FCO_CLOSE) and out.fco_hooked:
            new_ang = project_tip_to_fco_angle(tip_cmd, fco_angle)
            fco_omega = (new_ang - fco_angle) / cfg.dt
            fco_angle = new_ang
        else:
            fco_omega = 0.0

        now_s += cfg.dt

    task_ok = False
    if not estop and fault_type == FaultType.NONE and mad_viol_steps == 0 and self_coll_steps == 0:
        if cfg.task == TaskType.CLAMP_INSTALL:
            task_ok = ctrl.planner.done and clamp_torque >= CLAMP_TORQUE_NOMINAL_NM * 0.98
        elif cfg.task == TaskType.FCO_OPEN:
            task_ok = ctrl.planner.done and abs(fco_angle - FCO_ANGLE_OPEN_RAD) < math.radians(6.0)
        elif cfg.task == TaskType.FCO_CLOSE:
            task_ok = ctrl.planner.done and abs(fco_angle - FCO_ANGLE_CLOSED_RAD) < math.radians(6.0)

    return EpisodeResult(
        config=cfg,
        success=task_ok,
        duration_s=now_s,
        estop_triggered=estop,
        estop_reason=estop_reason,
        fault_type=fault_type.value,
        min_wrist_phase_dist_m=min_wrist_phase,
        min_metal_phase_dist_m=min_metal_phase,
        min_metal_center_phase_dist_m=min_metal_center_phase,
        min_metal_ground_dist_m=min_metal_ground,
        mad_violation_steps=mad_viol_steps,
        mad_1m_violation_steps=mad_1m_viol_steps,
        self_collision_steps=self_coll_steps,
        min_self_bucket_clr_m=min_self_clr,
        max_e_wrist_kv_m=max_e_wrist,
        max_e_tip_kv_m=max_e_tip,
        max_flashover_prob=max_fo_prob,
        max_i_phase_a=max_i_phase,
        max_i_boom_leakage_ua=max_leak,
        clamp_arc_energy_j=circuit.state.clamp_arc_energy_j,
        fco_arc_energy_j=circuit.state.fco_arc_energy_j,
        fco_arc_duration_s=circuit.state.fco_arc_duration_s,
        incident_energy_cal_cm2=circuit.state.incident_energy_cal_cm2,
        mean_rtt_ms=float(np.mean(rtt_samples)) if rtt_samples else 0.0,
        max_rtt_ms=float(np.max(rtt_samples)) if rtt_samples else 0.0,
        mean_video_age_ms=float(np.mean(vid_age_samples)) if vid_age_samples else 0.0,
        mean_loop_delay_ms=float(np.mean(loop_delay_samples)) if loop_delay_samples else 0.0,
        packet_loss_rate=link.metrics.loss_rate,
        watchdog_hold_steps=watchdog_hold_steps,
        mean_speed_cap_ratio=float(np.mean(spd_cap_samples)) if spd_cap_samples else 1.0,
        mean_beta=float(np.mean(beta_samples)) if beta_samples else 0.0,
        cbf_interventions=cbf_count,
        max_joint_torque_ratio=max_tau_ratio,
        final_clamp_torque_nm=clamp_torque,
        final_fco_angle_deg=math.degrees(fco_angle),
        mean_tracking_err_m=float(np.mean(err_samples)) if err_samples else 0.0,
        history=hist if record_history else {},
        stages=stages if record_history else [],
    )
