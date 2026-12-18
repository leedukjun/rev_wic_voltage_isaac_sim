#!/usr/bin/env python3
"""Train PPO (rsl-rl v5) for 22 kV Shared Autonomy in Isaac Lab v3.0.0 GA on Brev GPU.

Usage:
    python scripts/train_isaac_rl.py --task HV22kV-Clamp-SharedAutonomy-v0 --num_envs 512 --max_iterations 300
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

from hv22kv.constants import DECIMATION, OUTPUTS_DIR, SIM_DT
from hv22kv.isaac_env.compat import PHYSICS_BACKENDS, build_physics_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HV22kV PPO in Isaac Lab v3.0.0 GA")
    parser.add_argument(
        "--task",
        default="HV22kV-Clamp-SharedAutonomy-v0",
        choices=[
            "HV22kV-Clamp-SharedAutonomy-v0",
            "HV22kV-FCO-Open-SharedAutonomy-v0",
            "HV22kV-FCO-Close-SharedAutonomy-v0",
        ],
    )
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--max_iterations", type=int, default=300)
    parser.add_argument("--physics_backend", choices=PHYSICS_BACKENDS, default="kit")
    add_launcher_args(parser)
    args_cli = parser.parse_args()

    physics_cfg = build_physics_cfg(args_cli.physics_backend)
    sim_cfg = SimulationCfg(dt=SIM_DT, render_interval=DECIMATION, device=args_cli.device, physics=physics_cfg)

    with launch_simulation(sim_cfg, args_cli):
        import gymnasium as gym
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner

        from hv22kv.isaac_env import register_tasks
        from hv22kv.isaac_env.env_cfg import (
            HV22kVClampEnvCfg,
            HV22kVFCOCloseEnvCfg,
            HV22kVFCOOpenEnvCfg,
            build_ppo_runner_cfg,
        )

        register_tasks()
        cfg_map = {
            "HV22kV-Clamp-SharedAutonomy-v0": HV22kVClampEnvCfg,
            "HV22kV-FCO-Open-SharedAutonomy-v0": HV22kVFCOOpenEnvCfg,
            "HV22kV-FCO-Close-SharedAutonomy-v0": HV22kVFCOCloseEnvCfg,
        }
        env_cfg = cfg_map[args_cli.task]()
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device
        env_cfg.sim.physics = physics_cfg

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env)

        agent_cfg = build_ppo_runner_cfg(experiment_name=args_cli.task.lower())
        agent_cfg.max_iterations = args_cli.max_iterations
        agent_dict = agent_cfg.to_dict()
        # Ensure compatibility with rsl-rl v5 (separate actor/critic MLPModel + strip deprecated keys)
        agent_dict.setdefault("obs_groups", {"actor": ["policy"], "critic": ["policy"]})
        agent_dict.pop("policy", None)
        if not isinstance(agent_dict.get("actor"), dict) or not agent_dict["actor"].get("class_name"):
            agent_dict["actor"] = {
                "class_name": "MLPModel",
                "hidden_dims": [256, 128, 64],
                "activation": "elu",
                "obs_normalization": True,
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
            }
        if not isinstance(agent_dict.get("critic"), dict) or not agent_dict["critic"].get("class_name"):
            agent_dict["critic"] = {
                "class_name": "MLPModel",
                "hidden_dims": [256, 128, 64],
                "activation": "elu",
                "obs_normalization": True,
            }
        try:
            import inspect
            from rsl_rl.utils.utils import resolve_callable

            def _clean_rsl_cfg(d):
                if not isinstance(d, dict) or "class_name" not in d:
                    return d
                cls = resolve_callable(d["class_name"])
                sig = inspect.signature(cls.__init__).parameters
                has_kw = any(x.kind == 4 for x in sig.values())
                return {
                    k: (_clean_rsl_cfg(v) if isinstance(v, dict) else v)
                    for k, v in d.items()
                    if has_kw or k == "class_name" or k in sig
                }

            for role in ("actor", "critic", "algorithm"):
                if isinstance(agent_dict.get(role), dict):
                    agent_dict[role] = _clean_rsl_cfg(agent_dict[role])
        except Exception as exc:
            print(f"[Train][Warn] Skipped rsl-rl config signature filter: {exc}")

        log_dir = os.path.join(OUTPUTS_DIR, "logs", "rsl_rl", args_cli.task.lower())
        os.makedirs(log_dir, exist_ok=True)

        runner = OnPolicyRunner(env, agent_dict, log_dir=log_dir, device=args_cli.device)
        runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

        w_dir = os.path.join(OUTPUTS_DIR, "weights")
        os.makedirs(w_dir, exist_ok=True)
        out_pt = os.path.join(w_dir, f"{args_cli.task.lower()}.pt")
        runner.save(out_pt)
        print(f"[Train] Saved checkpoint to {out_pt}")
        env.close()


if __name__ == "__main__":
    main()
