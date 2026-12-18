"""GPU-vectorized ActionTerm: 5G DelayBuffer + Shared Autonomy + CBF + DLS IK UR10e."""

from __future__ import annotations

import math

import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer
from isaaclab.utils.math import quat_apply, subtract_frame_transforms

from hv22kv.constants import (
    CONDUCTOR_YZ,
    FCO_C_RING_CLOSED,
    FCO_XARM_X,
    MAD_QCVN_22KV_M,
    MAIN_XARM_X,
    MAIN_XARM_Z,
    PHASE_NAMES,
    TOOL_AXIS_CLAMP,
    TOOL_AXIS_FCO,
    TOOL_LENGTH_M,
    UR10E_JOINT_NAMES,
    UR10E_SAFE_WRIST_REACH_M,
    UR10E_WRIST_SHELL_RADIUS_M,
)
from hv22kv.control.kinematics import axis_to_quat_xyzw
from hv22kv.isaac_env.compat import set_joint_pos_target, to_torch


def _find_wrist_body_idx(robot) -> int:
    names = list(getattr(robot, "body_names", []))
    for cand in ("wrist_3_link", "tool0", "ee_link", "flange"):
        if names and cand not in names:
            continue
        try:
            ids, _ = robot.find_bodies([cand])
            if len(ids) > 0:
                return int(ids[0])
        except ValueError:
            continue
    return robot.num_bodies - 1


class HV22kVSharedAutonomyAction(ActionTerm):
    """Receive 4D RL residual [-1, 1]: [vx, vy, vz, act_rate] -> 5G delay -> CBF -> DLS IK."""

    cfg: HV22kVSharedAutonomyActionCfg

    def __init__(self, cfg: HV22kVSharedAutonomyActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._robot = env.scene[cfg.asset_name]
        self._arm_ids, _ = self._robot.find_joints(list(UR10E_JOINT_NAMES), preserve_order=True)
        self._wrist_idx = _find_wrist_body_idx(self._robot)
        self._jac_idx = self._wrist_idx - 1 if self._robot.is_fixed_base else self._wrist_idx
        self._jac_joint_ids = [j + self._robot.num_base_dofs for j in self._arm_ids]

        self._ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": 0.05},
            ),
            num_envs=self.num_envs,
            device=self.device,
        )
        n = self.num_envs
        self._raw = torch.zeros((n, 4), device=self.device)
        self._processed = torch.zeros((n, 4), device=self.device)
        self._cmd_tip_e = torch.zeros((n, 3), device=self.device)
        ax = TOOL_AXIS_CLAMP if cfg.task_kind == "clamp" else TOOL_AXIS_FCO
        ax_t = torch.tensor(ax, device=self.device, dtype=torch.float32)
        self._tool_axis = (ax_t / torch.linalg.norm(ax_t)).unsqueeze(0).repeat(n, 1)
        q_des = torch.tensor(axis_to_quat_xyzw(ax), device=self.device, dtype=torch.float32)
        self._tool_quat = q_des.unsqueeze(0).repeat(n, 1)

        # 5G/4G delay (120 Hz physics steps): default 1..12 steps (~8..100 ms RTT/2)
        self._delay = DelayBuffer(
            cfg.max_delay_steps, n, self.device, min_lag=cfg.min_delay_steps, hold_prob=1.0
        )
        # (y, z) coordinates of the 3 phase conductors for fast GPU CBF projection
        self._phase_yz = torch.tensor(
            [CONDUCTOR_YZ[ph] for ph in PHASE_NAMES], device=self.device, dtype=torch.float32
        )
        self._fco_top_c = torch.tensor(FCO_C_RING_CLOSED, device=self.device, dtype=torch.float32)

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed

    def _wrist_and_tip_e(self):
        origins = to_torch(self._env.scene.env_origins)
        w_pose = to_torch(self._robot.data.body_pose_w)[:, self._wrist_idx]
        w_pos_e = w_pose[:, :3] - origins
        w_quat = w_pose[:, 3:7]
        local_z = torch.zeros_like(w_pos_e)
        local_z[:, 2] = TOOL_LENGTH_M
        tip_e = w_pos_e + quat_apply(w_quat, local_z)
        return w_pos_e, w_quat, tip_e

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0.0
        self._processed[ids] = 0.0
        self._delay.reset(env_ids)
        self._ik.reset(env_ids=env_ids)
        if hasattr(self._env.sim, "forward"):
            self._env.sim.forward()
        _, _, tip_e = self._wrist_and_tip_e()
        self._cmd_tip_e[ids] = tip_e[ids]

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        delayed = self._delay.compute(actions)
        if hasattr(self._env, "hv_delay_ms") and hasattr(self._delay, "time_lags"):
            self._env.hv_delay_ms[:] = to_torch(self._delay.time_lags).float() * (self._env.step_dt * 1e3)
        v_max = self.cfg.max_speed_m_s
        self._processed[:, :3] = torch.clamp(delayed[:, :3], -1.0, 1.0) * v_max
        self._processed[:, 3] = torch.clamp(delayed[:, 3], -1.0, 1.0)

    def _cbf_project_gpu(self, v_cmd: torch.Tensor, wrist_e: torch.Tensor) -> torch.Tensor:
        """GPU-vectorized CBF barrier: keep UR10e wrist outer shell >= MAD (QCVN 25:2025/BCT Table 1.3)."""
        if not self.cfg.enable_cbf:
            return v_cmd
        v = v_cmd.clone()
        alpha = self.cfg.cbf_alpha
        mad_center = MAD_QCVN_22KV_M + UR10E_WRIST_SHELL_RADIUS_M
        # 1. 3 phase conductors (infinite along X)
        for p_idx in range(3):
            diff_yz = wrist_e[:, 1:3] - self._phase_yz[p_idx].unsqueeze(0)
            dist = torch.linalg.norm(diff_yz, dim=-1, keepdim=True).clamp(min=1e-4)
            n_yz = diff_yz / dist
            h = dist - mad_center
            vn = torch.sum(n_yz * v[:, 1:3], dim=-1, keepdim=True)
            viol = (-alpha * h) - vn
            push = torch.clamp(viol, min=0.0) * (h < 0.35).float()
            v[:, 1:3] = v[:, 1:3] + push * n_yz
        # 2. Top terminal of Phase C FCO (energized at 22 kV)
        df = wrist_e - self._fco_top_c.unsqueeze(0)
        dist_f = torch.linalg.norm(df, dim=-1, keepdim=True).clamp(min=1e-4)
        nf = df / dist_f
        hf = dist_f - (mad_center + 0.025)
        vnf = torch.sum(nf * v, dim=-1, keepdim=True)
        v = v + torch.clamp((-alpha * hf) - vnf, min=0.0) * (hf < 0.35).float() * nf
        # 3. Grounded main crossarm & FCO crossarm
        x_arm = max(MAIN_XARM_X, FCO_XARM_X)
        dx = (wrist_e[:, 0] - x_arm).clamp(min=1e-4)
        h_x = (dx - mad_center).unsqueeze(-1)
        viol_x = (-alpha * h_x) - v[:, 0:1]
        v[:, 0:1] = v[:, 0:1] + torch.clamp(viol_x, min=0.0) * (h_x < 0.35).float()
        return v

    def apply_actions(self) -> None:
        wrist_e, _, _ = self._wrist_and_tip_e()
        v_safe = self._cbf_project_gpu(self._processed[:, :3], wrist_e)
        dt = self._env.physics_dt
        self._cmd_tip_e = self._cmd_tip_e + v_safe * dt
        # Derive target tool0 wrist position from tip and 0.82 m hotstick axis
        cmd_wrist_e = self._cmd_tip_e - TOOL_LENGTH_M * self._tool_axis

        root_pose_w = to_torch(self._robot.data.root_pose_w)
        origins = to_torch(self._env.scene.env_origins)
        cmd_wrist_w = cmd_wrist_e + origins
        w_pos_b, w_quat_b = subtract_frame_transforms(
            root_pose_w[:, :3], root_pose_w[:, 3:7], cmd_wrist_w, self._tool_quat
        )
        # Clamp UR10e wrist safe reach radius (1.18 m)
        r = torch.linalg.norm(w_pos_b, dim=-1, keepdim=True).clamp(min=1e-5)
        w_pos_b = w_pos_b * torch.clamp(UR10E_SAFE_WRIST_REACH_M / r, max=1.0)

        ee_pose_w = to_torch(self._robot.data.body_pose_w)[:, self._wrist_idx]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, :3], root_pose_w[:, 3:7], ee_pose_w[:, :3], ee_pose_w[:, 3:7]
        )
        jac_full = to_torch(self._robot.data.body_link_jacobian_w)
        j_idx = self._wrist_idx if jac_full.shape[1] == self._robot.num_bodies else self._jac_idx
        jacobian = jac_full[:, j_idx, :, self._jac_joint_ids]
        q_now = to_torch(self._robot.data.joint_pos)[:, self._arm_ids]

        self._ik.set_command(torch.cat([w_pos_b, w_quat_b], dim=-1), ee_pos=ee_pos_b, ee_quat=ee_quat_b)
        q_des = self._ik.compute(ee_pos_b, ee_quat_b, jacobian, q_now)
        set_joint_pos_target(self._robot, q_des, joint_ids=self._arm_ids)


@configclass
class HV22kVSharedAutonomyActionCfg(ActionTermCfg):
    class_type: type = HV22kVSharedAutonomyAction
    asset_name: str = "robot"
    task_kind: str = "clamp"  # "clamp" | "fco"
    max_speed_m_s: float = 0.40
    min_delay_steps: int = 1
    max_delay_steps: int = 4  # 1..4 control steps at 20 Hz = 50..200 ms RTT
    enable_cbf: bool = True
    cbf_alpha: float = 4.0
