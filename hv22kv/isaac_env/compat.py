"""Isaac Lab v3.0.0 GA compatibility helpers (ProxyArray .torch, PhysxCfg, *_index)."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

PHYSICS_BACKENDS = ("kit", "ovphysx")


def to_torch(x):
    """Convert ProxyArray (Isaac Lab v3.0) or torch.Tensor to torch.Tensor."""
    return x.torch if hasattr(x, "torch") else x


def build_physics_cfg(backend: str = "kit", max_patches: int = 2 ** 18):
    if backend not in PHYSICS_BACKENDS:
        raise ValueError(f"backend must be in {PHYSICS_BACKENDS}, got {backend!r}")
    if backend == "ovphysx":
        from isaaclab_ov.physics import OvPhysxCfg

        return OvPhysxCfg(gpu_max_rigid_patch_count=max_patches)
    try:
        from isaaclab_physx.physics import PhysxCfg
    except ImportError:
        from isaaclab.sim import PhysxCfg
    return PhysxCfg(gpu_max_rigid_patch_count=max_patches)


def set_joint_pos_target(articulation, value, joint_ids=None, env_ids=None) -> None:
    if hasattr(articulation, "actuators") and hasattr(articulation.actuators, "target_command"):
        kw = {"value": value}
        if joint_ids is not None:
            kw["joint_ids"] = joint_ids
        if env_ids is not None:
            kw["env_ids"] = env_ids
        articulation.actuators.target_command.set_position_index(**kw)
    else:
        articulation.set_joint_position_target(value, joint_ids=joint_ids, env_ids=env_ids)


def set_joint_vel_target(articulation, value, joint_ids=None, env_ids=None) -> bool:
    """Set feedforward joint velocity targets if supported by the articulation API."""
    if hasattr(articulation, "actuators") and hasattr(articulation.actuators, "target_command"):
        tc = articulation.actuators.target_command
        if hasattr(tc, "set_velocity_index"):
            kw = {"value": value}
            if joint_ids is not None:
                kw["joint_ids"] = joint_ids
            if env_ids is not None:
                kw["env_ids"] = env_ids
            try:
                tc.set_velocity_index(**kw)
                return True
            except (AttributeError, TypeError) as exc:
                print(f"[Warn] set_velocity_index unavailable, using position-only PD: {exc}")
                return False
        return False
    if hasattr(articulation, "set_joint_velocity_target"):
        articulation.set_joint_velocity_target(value, joint_ids=joint_ids, env_ids=env_ids)
        return True
    return False


def write_joint_state(articulation, pos, vel, env_ids=None) -> None:
    if hasattr(articulation, "write_joint_position_to_sim_index"):
        kw_p = {"position": pos}
        kw_v = {"velocity": vel}
        if env_ids is not None:
            kw_p["env_ids"] = env_ids
            kw_v["env_ids"] = env_ids
        articulation.write_joint_position_to_sim_index(**kw_p)
        articulation.write_joint_velocity_to_sim_index(**kw_v)
    else:
        articulation.write_joint_state_to_sim(pos, vel, env_ids=env_ids)


def write_root_pose(rigid_obj, root_pose_xyzw, env_ids=None) -> None:
    """Update [M, 7] pose (x,y,z,qx,qy,qz,qw) for kinematic RigidObject."""
    if hasattr(rigid_obj, "write_root_pose_to_sim_index"):
        kw = {"root_pose": root_pose_xyzw}
        if env_ids is not None:
            kw["env_ids"] = env_ids
        rigid_obj.write_root_pose_to_sim_index(**kw)
    else:
        rigid_obj.write_root_pose_to_sim(root_pose_xyzw, env_ids=env_ids)


def quat_y_rot_xyzw(angle_rad: float) -> Tuple[float, float, float, float]:
    """Quaternion (x, y, z, w) rotating around +Y axis by `angle_rad`."""
    return (0.0, math.sin(0.5 * angle_rad), 0.0, math.cos(0.5 * angle_rad))


def set_camera_look_at(camera, eye_xyz: Sequence[float], target_xyz: Sequence[float], device) -> None:
    """Aim an Isaac Lab Camera (single env) from `eye_xyz` toward `target_xyz` with +Z up."""
    import torch

    eye_t = torch.tensor([[float(eye_xyz[0]), float(eye_xyz[1]), float(eye_xyz[2])]], device=device, dtype=torch.float32)
    tgt_t = torch.tensor([[float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])]], device=device, dtype=torch.float32)
    if hasattr(camera, "set_world_poses_from_view"):
        try:
            camera.set_world_poses_from_view(eyes=eye_t, targets=tgt_t)
            return
        except TypeError:
            pass
    q_ros = look_at_quat_ros_xyzw(eye_xyz, target_xyz)
    q_t = torch.tensor([list(q_ros)], device=device, dtype=torch.float32)
    camera.set_world_poses(positions=eye_t, orientations=q_t, convention="ros")


def look_at_quat_ros_xyzw(
    eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)
) -> Tuple[float, float, float, float]:
    """Compute quaternion (x, y, z, w) for CameraCfg convention='ros' (+Z toward target, +Y down)."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    fwd = t - e
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, u)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    down = np.cross(fwd, right)
    r = np.column_stack([right, down, fwd])
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (r[2, 1] - r[1, 2]) * s
        qy = (r[0, 2] - r[2, 0]) * s
        qz = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    return (float(qx), float(qy), float(qz), float(qw))
