"""Observation, reward, termination, and event functions for Isaac Lab v3.0.0 GA."""

from __future__ import annotations

import math
import os

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply

from hv22kv.constants import (
    CLAMP_TARGET_POS,
    CONDUCTOR_YZ,
    E_LIMIT_WRIST_KV_M,
    E_WARN_WRIST_KV_M,
    FCO_ANGLE_CLOSED_RAD,
    FCO_ANGLE_OPEN_RAD,
    FCO_HINGE_X,
    FCO_HINGE_Z,
    FCO_PHASE_Y,
    FIELD_MAP_PATH,
    FLASHOVER_HARD_GAP_M,
    MAD_QCVN_22KV_M,
    PHASE_NAMES,
    TOOL_LENGTH_M,
    UR10E_HOME_Q,
    UR10E_JOINT_NAMES,
    fco_ring_pos,
)
from hv22kv.electrical.electric_field import FieldMap3D
from hv22kv.isaac_env.compat import quat_y_rot_xyzw, set_joint_pos_target, to_torch, write_joint_state, write_root_pose


def _ensure_hv_buffers(env: ManagerBasedRLEnv) -> None:
    if hasattr(env, "_hv_ready"):
        return
    n = env.num_envs
    dev = env.device
    env.hv_delay_ms = torch.zeros(n, device=dev)
    env.hv_target_e = torch.tensor(CLAMP_TARGET_POS, device=dev, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
    env.hv_phase_yz = torch.tensor([CONDUCTOR_YZ[ph] for ph in PHASE_NAMES], device=dev, dtype=torch.float32)
    env.hv_arm_ids, _ = env.scene["robot"].find_joints(list(UR10E_JOINT_NAMES), preserve_order=True)
    robot = env.scene["robot"]
    names = list(getattr(robot, "body_names", []))
    wrist_idx = robot.num_bodies - 1
    for cand in ("wrist_3_link", "tool0", "ee_link", "flange"):
        if names and cand not in names:
            continue
        try:
            ids, _ = robot.find_bodies([cand])
            if len(ids) > 0:
                wrist_idx = int(ids[0])
                break
        except ValueError:
            continue
    env.hv_wrist_idx = wrist_idx
    if os.path.isfile(FIELD_MAP_PATH):
        env.hv_fmap = FieldMap3D.load(FIELD_MAP_PATH).to_torch(device=str(dev))
    else:
        env.hv_fmap = None
    env._hv_ready = True


def _wrist_and_tip_e(env: ManagerBasedRLEnv):
    _ensure_hv_buffers(env)
    robot = env.scene["robot"]
    w_pose = to_torch(robot.data.body_pose_w)[:, env.hv_wrist_idx]
    w_e = w_pose[:, :3] - to_torch(env.scene.env_origins)
    z_loc = torch.zeros_like(w_e)
    z_loc[:, 2] = TOOL_LENGTH_M
    t_e = w_e + quat_apply(w_pose[:, 3:7], z_loc)
    return w_e, t_e


def _min_wrist_phase_dist(env: ManagerBasedRLEnv) -> torch.Tensor:
    w_e, _ = _wrist_and_tip_e(env)
    diff = w_e[:, None, 1:3] - env.hv_phase_yz[None, :, :]
    return torch.linalg.norm(diff, dim=-1).min(dim=-1).values


def _wrist_efield_kv_m(env: ManagerBasedRLEnv) -> torch.Tensor:
    w_e, _ = _wrist_and_tip_e(env)
    if env.hv_fmap is not None:
        return env.hv_fmap.query_e_rms(w_e)
    # Quick approximation E ~ V / (r * ln(2h/r0)) if field_map_22kv.npz has not been generated
    d = _min_wrist_phase_dist(env).clamp(min=0.05)
    return 12.7 / (d * 7.5)


# ---- Observations ----
def arm_joint_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    _ensure_hv_buffers(env)
    return to_torch(env.scene["robot"].data.joint_pos)[:, env.hv_arm_ids]


def arm_joint_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    _ensure_hv_buffers(env)
    return to_torch(env.scene["robot"].data.joint_vel)[:, env.hv_arm_ids]


def tip_to_target_err(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, t_e = _wrist_and_tip_e(env)
    return env.hv_target_e - t_e


def safety_telemetry_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """[min_wrist_phase_m, e_wrist_norm, delay_ms_norm] -> [N, 3]."""
    d_min = _min_wrist_phase_dist(env).unsqueeze(-1)
    e_norm = (_wrist_efield_kv_m(env) / E_LIMIT_WRIST_KV_M).unsqueeze(-1)
    lag_norm = (env.hv_delay_ms / 150.0).unsqueeze(-1)
    return torch.cat([d_min, e_norm, lag_norm], dim=-1)


# ---- Rewards ----
def rew_reach_target(env: ManagerBasedRLEnv, std: float = 0.25) -> torch.Tensor:
    dist = torch.linalg.norm(tip_to_target_err(env), dim=-1)
    return 1.0 - torch.tanh(dist / std)


def rew_mad_violation_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    d_min = _min_wrist_phase_dist(env)
    return torch.clamp(MAD_QCVN_22KV_M - d_min, min=0.0)


def rew_efield_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    e_w = _wrist_efield_kv_m(env)
    return torch.clamp(e_w - E_WARN_WRIST_KV_M, min=0.0) / E_LIMIT_WRIST_KV_M


def rew_action_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.sum(to_torch(env.action_manager.action) ** 2, dim=-1)


def rew_precision_bonus(env: ManagerBasedRLEnv, tol_m: float = 0.02) -> torch.Tensor:
    dist = torch.linalg.norm(tip_to_target_err(env), dim=-1)
    return (dist < tol_m).float()


# ---- Terminations ----
def done_flashover(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _min_wrist_phase_dist(env) < FLASHOVER_HARD_GAP_M


def done_success(env: ManagerBasedRLEnv, tol_m: float = 0.015) -> torch.Tensor:
    return torch.linalg.norm(tip_to_target_err(env), dim=-1) < tol_m


# ---- Events (Reset + Domain Randomization) ----
def reset_hv_task(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    task_kind: str = "clamp",
    fco_open_init: bool = False,
    target_noise_m: float = 0.03,
) -> None:
    _ensure_hv_buffers(env)
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    m = len(env_ids)
    if m == 0:
        return

    robot = env.scene["robot"]
    q_def = to_torch(robot.data.default_joint_pos)[env_ids].clone()
    dq_def = torch.zeros_like(q_def)
    home = torch.tensor(UR10E_HOME_Q, device=env.device, dtype=torch.float32).unsqueeze(0).repeat(m, 1)
    home = home + (torch.rand_like(home) * 2.0 - 1.0) * 0.08
    q_def[:, env.hv_arm_ids] = home
    write_joint_state(robot, q_def, dq_def, env_ids=env_ids)
    set_joint_pos_target(robot, home, joint_ids=env.hv_arm_ids, env_ids=env_ids)

    fco = env.scene["fco_c"]
    ang = FCO_ANGLE_OPEN_RAD if fco_open_init else FCO_ANGLE_CLOSED_RAD
    origins = to_torch(env.scene.env_origins)[env_ids]
    fco_pose = torch.zeros((m, 7), device=env.device, dtype=torch.float32)
    fco_pose[:, 0] = origins[:, 0] + FCO_HINGE_X
    fco_pose[:, 1] = origins[:, 1] + FCO_PHASE_Y["C"]
    fco_pose[:, 2] = origins[:, 2] + FCO_HINGE_Z
    fco_pose[:, 3:7] = torch.tensor(quat_y_rot_xyzw(ang), device=env.device, dtype=torch.float32)
    write_root_pose(fco, fco_pose, env_ids=env_ids)
    if hasattr(env.sim, "forward"):
        env.sim.forward()

    if task_kind == "clamp":
        base_tgt = CLAMP_TARGET_POS
    else:
        base_tgt = fco_ring_pos("C", ang)
    tgt = torch.tensor(base_tgt, device=env.device, dtype=torch.float32).unsqueeze(0).repeat(m, 1)
    tgt += (torch.rand_like(tgt) * 2.0 - 1.0) * target_noise_m
    env.hv_target_e[env_ids] = tgt
