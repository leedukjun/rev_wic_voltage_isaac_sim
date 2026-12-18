"""UR10e ArticulationCfg configuration (1:1 datasheet) for Isaac Lab v3.0.0 GA."""

from __future__ import annotations

from hv22kv.constants import (
    ROBOT_BASE_POS,
    ROBOT_BASE_QUAT_XYZW,
    UR10E_EFFORT_LIMITS_NM,
    UR10E_HOME_Q,
    UR10E_JOINT_NAMES,
    UR10E_VEL_LIMITS_RAD_S,
)


def build_ur10e_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    disable_gravity: bool = False,
    enable_self_collisions: bool = True,
    shoulder_stiffness: float = 1200.0,
    shoulder_damping: float = 110.0,
    wrist_stiffness: float = 500.0,
    wrist_damping: float = 45.0,
):
    """Load UR10e (or UR10 if asset release only has UR10) and apply exact UR10e limits."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    import isaaclab_assets.robots.universal_robots as ur_mod

    base_cfg = getattr(ur_mod, "UR10e_CFG", None) or getattr(ur_mod, "UR10_CFG", None)
    if base_cfg is None:
        raise RuntimeError("UR10e_CFG or UR10_CFG not found in isaaclab_assets.robots.universal_robots")

    init_q = {name: float(val) for name, val in zip(UR10E_JOINT_NAMES, UR10E_HOME_Q)}
    effort_dict = {name: float(val) for name, val in zip(UR10E_JOINT_NAMES, UR10E_EFFORT_LIMITS_NM)}
    vel_dict = {name: float(val) for name, val in zip(UR10E_JOINT_NAMES, UR10E_VEL_LIMITS_RAD_S)}

    cfg: ArticulationCfg = base_cfg.replace(prim_path=prim_path)
    cfg.init_state.pos = ROBOT_BASE_POS
    cfg.init_state.rot = ROBOT_BASE_QUAT_XYZW
    cfg.init_state.joint_pos = init_q
    if cfg.spawn is not None and hasattr(cfg.spawn, "rigid_props"):
        if cfg.spawn.rigid_props is None:
            cfg.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(disable_gravity=disable_gravity)
        else:
            cfg.spawn.rigid_props.disable_gravity = disable_gravity
    if cfg.spawn is not None and hasattr(cfg.spawn, "articulation_props"):
        if cfg.spawn.articulation_props is None:
            cfg.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=enable_self_collisions
            )
        else:
            cfg.spawn.articulation_props.enabled_self_collisions = enable_self_collisions
    if cfg.spawn is not None and hasattr(cfg.spawn, "activate_contact_sensors"):
        cfg.spawn.activate_contact_sensors = True

    cfg.actuators = {
        "shoulder_elbow": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"],
            joint_effort_limit={k: effort_dict[k] for k in UR10E_JOINT_NAMES[:3]},
            joint_velocity_limit={k: vel_dict[k] for k in UR10E_JOINT_NAMES[:3]},
            stiffness=shoulder_stiffness,
            damping=shoulder_damping,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
            joint_effort_limit={k: effort_dict[k] for k in UR10E_JOINT_NAMES[3:]},
            joint_velocity_limit={k: vel_dict[k] for k in UR10E_JOINT_NAMES[3:]},
            stiffness=wrist_stiffness,
            damping=wrist_damping,
        ),
    }
    return cfg
