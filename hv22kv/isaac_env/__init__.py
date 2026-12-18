"""Register 3 Gymnasium environments for Isaac Lab v3.0.0 GA."""


def register_tasks() -> None:
    import gymnasium as gym
    from hv22kv.isaac_env.env_cfg import (
        HV22kVClampEnvCfg,
        HV22kVFCOCloseEnvCfg,
        HV22kVFCOOpenEnvCfg,
    )

    specs = [
        ("HV22kV-Clamp-SharedAutonomy-v0", HV22kVClampEnvCfg),
        ("HV22kV-FCO-Open-SharedAutonomy-v0", HV22kVFCOOpenEnvCfg),
        ("HV22kV-FCO-Close-SharedAutonomy-v0", HV22kVFCOCloseEnvCfg),
    ]
    for task_id, cfg_cls in specs:
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": cfg_cls},
            )
