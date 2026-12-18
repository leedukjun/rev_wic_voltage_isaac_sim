"""ManagerBasedRLEnvCfg & PPO (rsl-rl v5) configuration for Isaac Lab v3.0.0 GA."""

from __future__ import annotations

from dataclasses import field

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import time_out
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.utils import configclass

from hv22kv.constants import DECIMATION, SIM_DT
from hv22kv.isaac_env import mdp
from hv22kv.isaac_env.compat import build_physics_cfg
from hv22kv.isaac_env.scene_cfg import HV22kVBaseSceneCfg


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        arm_q = ObsTerm(func=mdp.arm_joint_pos)
        arm_dq = ObsTerm(func=mdp.arm_joint_vel)
        tip_err = ObsTerm(func=mdp.tip_to_target_err)
        safety = ObsTerm(func=mdp.safety_telemetry_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    reach = RewTerm(func=mdp.rew_reach_target, weight=3.0, params={"std": 0.30})
    precision = RewTerm(func=mdp.rew_precision_bonus, weight=10.0, params={"tol_m": 0.025})
    mad_pen = RewTerm(func=mdp.rew_mad_violation_penalty, weight=-25.0)
    efield_pen = RewTerm(func=mdp.rew_efield_penalty, weight=-5.0)
    action_l2 = RewTerm(func=mdp.rew_action_l2, weight=-0.05)


@configclass
class TerminationsCfg:
    time_out_term = DoneTerm(func=time_out, time_out=True)
    flashover = DoneTerm(func=mdp.done_flashover)
    success = DoneTerm(func=mdp.done_success, params={"tol_m": 0.015})


@configclass
class ClampActionsCfg:
    ctrl = mdp.HV22kVSharedAutonomyActionCfg(asset_name="robot", task_kind="clamp", max_delay_steps=4)


@configclass
class FCOActionsCfg:
    ctrl = mdp.HV22kVSharedAutonomyActionCfg(asset_name="robot", task_kind="fco", max_delay_steps=4)


@configclass
class ClampEventsCfg:
    reset = EventTerm(func=mdp.reset_hv_task, mode="reset", params={"task_kind": "clamp", "fco_open_init": False})


@configclass
class FCOOpenEventsCfg:
    reset = EventTerm(func=mdp.reset_hv_task, mode="reset", params={"task_kind": "fco", "fco_open_init": False})


@configclass
class FCOCloseEventsCfg:
    reset = EventTerm(func=mdp.reset_hv_task, mode="reset", params={"task_kind": "fco", "fco_open_init": True})


@configclass
class HV22kVClampEnvCfg(ManagerBasedRLEnvCfg):
    scene: HV22kVBaseSceneCfg = HV22kVBaseSceneCfg(num_envs=512, env_spacing=14.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ClampActionsCfg = ClampActionsCfg()
    events: ClampEventsCfg = ClampEventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = DECIMATION
        self.episode_length_s = 10.0
        self.sim.dt = SIM_DT
        self.sim.render_interval = DECIMATION
        if hasattr(self.sim, "physics"):
            self.sim.physics = build_physics_cfg("kit")


@configclass
class HV22kVFCOOpenEnvCfg(HV22kVClampEnvCfg):
    actions: FCOActionsCfg = FCOActionsCfg()
    events: FCOOpenEventsCfg = FCOOpenEventsCfg()


@configclass
class HV22kVFCOCloseEnvCfg(HV22kVClampEnvCfg):
    actions: FCOActionsCfg = FCOActionsCfg()
    events: FCOCloseEventsCfg = FCOCloseEventsCfg()


def build_ppo_runner_cfg(experiment_name: str = "hv22kv_shared_autonomy"):
    """Create RslRlOnPolicyRunnerCfg compatible with Isaac Lab v3.0.0 GA + rsl-rl v5."""
    import isaaclab_rl.rsl_rl as il_rsl
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

    mlp_cls = getattr(il_rsl, "RslRlMLPModelCfg", None)

    def _mlp(with_dist: bool):
        if mlp_cls is not None:
            kw = dict(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
            if with_dist:
                dist_cls = getattr(mlp_cls, "GaussianDistributionCfg", None)
                kw["distribution_cfg"] = (
                    dist_cls(init_std=0.5, std_type="scalar")
                    if dist_cls
                    else {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
                )
            return mlp_cls(**kw)
        d = {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True}
        if with_dist:
            d["distribution_cfg"] = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
        return d

    @configclass
    class _Cfg(RslRlOnPolicyRunnerCfg):
        num_steps_per_env = 24
        max_iterations = 500
        save_interval = 100
        obs_groups: dict = field(default_factory=lambda: {"actor": ["policy"], "critic": ["policy"]})
        actor = _mlp(with_dist=True)
        critic = _mlp(with_dist=False)
        algorithm = RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        )

    cfg = _Cfg()
    cfg.experiment_name = experiment_name
    return cfg
