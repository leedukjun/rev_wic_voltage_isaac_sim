"""InteractiveSceneCfg configuration for 22 kV pole + UR10e + FRP hotstick + FCO + clamp + arc flash."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from hv22kv.constants import (
    ASSETS_TEX_DIR,
    ASSETS_USD_DIR,
    CLAMP_TARGET_POS,
    FCO_ANGLE_CLOSED_RAD,
    FCO_HINGE_X,
    FCO_HINGE_Z,
    FCO_PHASE_Y,
)
from hv22kv.control.kinematics import axis_to_quat_xyzw
from hv22kv.isaac_env.compat import look_at_quat_ros_xyzw, quat_y_rot_xyzw
from hv22kv.isaac_env.robot_cfg import build_ur10e_cfg
from hv22kv.viz.textures import SUN_DIR_FROM

POLE_USD = os.path.join(ASSETS_USD_DIR, "pole_22kv.usda")
CLAMP_USD = os.path.join(ASSETS_USD_DIR, "hotline_clamp.usda")
FCO_C_USD = os.path.join(ASSETS_USD_DIR, "fco_fuse_tube_c.usda")
HOTSTICK_USD = os.path.join(ASSETS_USD_DIR, "frp_hotstick.usda")
ARC_FLASH_USD = os.path.join(ASSETS_USD_DIR, "arc_flash.usda")
ENV_OUTDOOR_USD = os.path.join(ASSETS_USD_DIR, "env_outdoor.usda")
SKY_HDR_PATH = os.path.join(ASSETS_TEX_DIR, "sky_daylight.hdr")
_SUN_ROT_XYZW = tuple(float(c) for c in axis_to_quat_xyzw(SUN_DIR_FROM))


def _build_sky_dome_cfg() -> AssetBaseCfg:
    if os.path.isfile(SKY_HDR_PATH):
        return AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(
                texture_file=SKY_HDR_PATH,
                texture_format="latlong",
                intensity=1250.0,
                color=(1.0, 1.0, 1.0),
            ),
        )
    return AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1150.0, color=(0.50, 0.68, 0.90)),
    )


def build_fco_c_cfg(prim_path: str = "{ENV_REGEX_NS}/FCOPhaseC") -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=FCO_C_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(FCO_HINGE_X, FCO_PHASE_Y["C"], FCO_HINGE_Z),
            rot=quat_y_rot_xyzw(FCO_ANGLE_CLOSED_RAD),
        ),
    )


def build_clamp_cfg(prim_path: str = "{ENV_REGEX_NS}/HotlineClamp") -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=CLAMP_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=CLAMP_TARGET_POS),
    )


def build_hotstick_cfg(prim_path: str = "{ENV_REGEX_NS}/FRPHotStick") -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=HOTSTICK_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.25, 1.45, 9.35)),
    )


def build_arc_flash_cfg(prim_path: str = "{ENV_REGEX_NS}/ArcFlash") -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=ARC_FLASH_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    )


@configclass
class HV22kVBaseSceneCfg(InteractiveSceneCfg):
    """Parallel RL training scene (RTX cameras disabled for fast execution with ovphysx/kit)."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1100.0, color=(0.95, 0.97, 1.0)),
    )
    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(intensity=2200.0, color=(1.0, 0.97, 0.92)),
    )
    pole = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Pole",
        spawn=sim_utils.UsdFileCfg(usd_path=POLE_USD),
    )
    robot: ArticulationCfg = build_ur10e_cfg(disable_gravity=False)
    fco_c: RigidObjectCfg = build_fco_c_cfg()
    clamp: RigidObjectCfg = build_clamp_cfg()


@configclass
class HV22kVCameraSceneCfg(HV22kVBaseSceneCfg):
    """Demo video recording scene (includes FRP hotstick, arc flash, outdoor corridor, and 4 RTX cameras)."""

    # Daylight HDRI sky dome (balanced ambient fill so outdoor shadows stay natural, not pitch black)
    # + angled warm directional sun (aligned with SUN_DIR_FROM) + outdoor utility corridor.
    dome_light = _build_sky_dome_cfg()
    sun_light = AssetBaseCfg(
        prim_path="/World/SunLight",
        spawn=sim_utils.DistantLightCfg(intensity=2600.0, angle=1.8, color=(1.0, 0.94, 0.84)),
        init_state=AssetBaseCfg.InitialStateCfg(rot=_SUN_ROT_XYZW),
    )
    outdoor_env = AssetBaseCfg(
        prim_path="/World/OutdoorEnv",
        spawn=sim_utils.UsdFileCfg(usd_path=ENV_OUTDOOR_USD),
    )
    # Match UR10e built-in gravity compensation and stiff servo tracking during joint-space replay.
    robot: ArticulationCfg = build_ur10e_cfg(
        disable_gravity=True,
        shoulder_stiffness=5000.0,
        shoulder_damping=180.0,
        wrist_stiffness=1800.0,
        wrist_damping=65.0,
    )
    hotstick: RigidObjectCfg = build_hotstick_cfg()
    arc_flash: RigidObjectCfg = build_arc_flash_cfg()

    overview_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverviewCam",
        update_period=0.0,
        height=540,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=15.0, focus_distance=5.5, horizontal_aperture=24.0, clipping_range=(0.1, 650.0)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(5.85, 2.25, 10.05),
            rot=look_at_quat_ros_xyzw((5.85, 2.25, 10.05), (0.85, 0.65, 8.95)),
            convention="ros",
        ),
    )
    closeup_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CloseupCam",
        update_period=0.0,
        height=540,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=15.5, focus_distance=3.1, horizontal_aperture=24.0, clipping_range=(0.05, 650.0)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(2.35, -1.75, 9.25),
            rot=look_at_quat_ros_xyzw((2.35, -1.75, 9.25), (0.95, 1.15, 9.22)),
            convention="ros",
        ),
    )
    wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/WristCam",
        update_period=0.0,
        height=540,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=14.0, focus_distance=1.0, horizontal_aperture=24.0, clipping_range=(0.04, 650.0)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.05, 1.58, 9.25),
            rot=look_at_quat_ros_xyzw((1.05, 1.58, 9.25), CLAMP_TARGET_POS),
            convention="ros",
        ),
    )
    ground_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/GroundCam",
        update_period=0.0,
        height=540,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=14.0, focus_distance=14.0, horizontal_aperture=24.0, clipping_range=(0.1, 650.0)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(-5.20, 14.50, 2.40),
            rot=look_at_quat_ros_xyzw((-5.20, 14.50, 2.40), (2.60, 1.80, 5.10)),
            convention="ros",
        ),
    )
