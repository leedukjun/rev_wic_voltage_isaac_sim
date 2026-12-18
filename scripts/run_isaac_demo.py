#!/usr/bin/env python3
"""Isaac Sim / Isaac Lab v3.0.0 GA demo on Brev GPU: 22 kV co-simulation + MP4 video with HUD.

Synchronized visualization:
- UR10e manipulator + 0.82 m FRP hotstick attached to `wrist_3_link`
- 22 kV hotline clamp tracking the hotstick tip, then secured onto Phase C
- Phase C FCO fuse tube rotating 15 <-> 135 deg around its bottom hinge
- Wireframe 0.70 m MAD safety zone rings around Phase C & Phase C FCO top
- Glowing arc-flash sphere during make/break arcing
- Live telemetry HUD bar (E_wrist, 22 kV V/I, leakage current, 5G RTT, AI beta, CBF, MAD)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

from hv22kv.constants import (
    CLAMP_TARGET_POS,
    FCO_ANGLE_CLOSED_RAD,
    FCO_ANGLE_OPEN_RAD,
    FCO_C_RING_CLOSED,
    FCO_HINGE_X,
    FCO_HINGE_Z,
    FCO_PHASE_Y,
    FIELD_MAP_PATH,
    OUTPUTS_DIR,
    SIM_DT,
    TOOL_LENGTH_M,
    UR10E_JOINT_NAMES,
    UR10E_VEL_LIMITS_RAD_S,
)
from hv22kv.control.shared_autonomy import ControlMode, TaskType
from hv22kv.electrical.electric_field import CSM3DElectricFieldSolver, FieldMap3D
from hv22kv.network.channel_5g import NetworkProfileName
from hv22kv.simulator import EpisodeConfig, run_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="HV22kV Isaac Sim / Lab v3.0.0 GA Demo + HUD MP4")
    parser.add_argument("--task", choices=["clamp_install", "fco_open", "fco_close"], default="clamp_install")
    parser.add_argument("--network", choices=["ideal", "5g_urllc", "5g_embb_rural", "4g_lte"], default="5g_embb_rural")
    parser.add_argument("--mode", choices=["teleop_only", "shared_autonomy", "autonomous_only"], default="shared_autonomy")
    parser.add_argument("--inject_slip", action="store_true", help="Inject operator hand slip (0.8..3.0 s) to test CBF.")
    parser.add_argument("--no_shield", action="store_true", help="Disable CBF safety shield (for comparison only).")
    parser.add_argument("--no_hud", action="store_true", help="Disable HUD overlay bar on output video.")
    parser.add_argument("--renderer", choices=["pathtracing", "realtime"], default="pathtracing", help="RTX render mode.")
    parser.add_argument("--spp", type=int, default=24, help="Samples per pixel when using --renderer pathtracing.")
    parser.add_argument("--layout", choices=["quad", "dual"], default="quad", help="Camera grid: quad (2x2) or dual (2x1).")
    parser.add_argument("--res", choices=["sd", "hd", "uhd"], default="hd", help="Output tier: hd=1920x1200 quad (4x960x540), uhd=2560x1568 quad.")
    parser.add_argument("--max_steps", type=int, default=0, help="Limit number of steps (0 = full episode; use >0 for smoke test).")
    parser.add_argument("--out_video", type=str, default="")
    add_launcher_args(parser)
    args_cli = parser.parse_args()
    args_cli.enable_cameras = True

    suffix = f"{args_cli.task}_{args_cli.network}"
    if args_cli.inject_slip:
        suffix += "_slip"
    if args_cli.no_shield:
        suffix += "_nocbf"
    out_video = args_cli.out_video or os.path.join(OUTPUTS_DIR, "videos", f"isaac_{suffix}.mp4")
    os.makedirs(os.path.dirname(out_video), exist_ok=True)

    # 1. Run 4-layer co-simulator at 120 Hz
    fmap = FieldMap3D.load(FIELD_MAP_PATH) if os.path.isfile(FIELD_MAP_PATH) else CSM3DElectricFieldSolver().build_field_map()
    slip_win = (0.8, 3.0) if args_cli.inject_slip else None
    slip_vec = (-0.25, -0.75, 0.65) if args_cli.inject_slip else (0.0, 0.0, 0.0)
    cfg = EpisodeConfig(
        task=TaskType(args_cli.task),
        mode=ControlMode(args_cli.mode),
        network=NetworkProfileName(args_cli.network),
        dt=SIM_DT,
        shield_enabled=not args_cli.no_shield,
        slip_window_s=slip_win,
        slip_vec_m_s=slip_vec,
    )
    print(f"[CoSim] Solving {args_cli.task} ({args_cli.network}, {args_cli.mode}, slip={args_cli.inject_slip})...")
    res = run_episode(cfg, fmap, record_history=True)
    summary = res.summary_dict()
    print(f"[CoSim] Summary: {json.dumps(summary)}")
    with open(out_video.replace(".mp4", "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2. Replay in Isaac Sim (kit) via Isaac Lab v3.0.0 GA
    from hv22kv.isaac_env.compat import (
        build_physics_cfg,
        quat_y_rot_xyzw,
        set_camera_look_at,
        set_joint_pos_target,
        set_joint_vel_target,
        to_torch,
        write_joint_state,
        write_root_pose,
    )
    from hv22kv.viz.hud import HUDFrameData, render_hud_frame, render_quad_hud_frame

    sim_cfg = SimulationCfg(dt=SIM_DT, render_interval=4, device=args_cli.device, physics=build_physics_cfg("kit"))
    with launch_simulation(sim_cfg, args_cli):
        import imageio.v2 as imageio
        import numpy as np
        import torch
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        from hv22kv.control.kinematics import axis_to_quat_xyzw, evaluate_self_and_bucket_clearance, ur10e_fk
        from hv22kv.isaac_env.mdp.actions import _find_wrist_body_idx
        from hv22kv.isaac_env.scene_cfg import HV22kVCameraSceneCfg

        sim = SimulationContext(sim_cfg)
        scene_cfg = HV22kVCameraSceneCfg(num_envs=1, env_spacing=14.0)
        if args_cli.layout == "quad":
            if args_cli.res == "sd":
                cw, ch, hud_bar_h = 640, 360, 96
            elif args_cli.res == "uhd":
                cw, ch, hud_bar_h = 1280, 720, 128
            else:
                cw, ch, hud_bar_h = 960, 540, 120
        else:
            if args_cli.res == "sd":
                cw, ch, hud_bar_h = 960, 540, 100
            else:
                cw, ch, hud_bar_h = 1280, 720, 128
            scene_cfg.wrist_cam = None
            scene_cfg.ground_cam = None
        for cam_cfg in (scene_cfg.overview_cam, scene_cfg.closeup_cam, scene_cfg.wrist_cam, scene_cfg.ground_cam):
            if cam_cfg is not None:
                cam_cfg.width, cam_cfg.height = cw, ch
        scene = InteractiveScene(scene_cfg)

        # Configure RTX Path Tracing (or Real-Time) + ACES filmic tone mapping + bloom.
        try:
            import carb.settings

            rtx_s = carb.settings.get_settings()
            if args_cli.renderer == "pathtracing":
                rtx_s.set("/rtx/rendermode", "PathTracing")
                rtx_s.set("/rtx/pathtracing/spp", int(args_cli.spp))
                rtx_s.set("/rtx/pathtracing/totalSpp", int(args_cli.spp))
                rtx_s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
                rtx_s.set("/rtx/pathtracing/maxBounces", 6)
                rtx_s.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 6)
                rtx_s.set("/rtx/pathtracing/fireflyFilter/enable", True)
            else:
                rtx_s.set("/rtx/rendermode", "RayTracedLighting")
            rtx_s.set("/rtx/post/tonemap/enabled", True)
            rtx_s.set("/rtx/post/tonemap/op", 4)  # ACES filmic tone mapping
            rtx_s.set("/rtx/post/tonemap/whitepoint", 1.0)
            rtx_s.set("/rtx/post/histogram/enabled", False)
            rtx_s.set("/rtx/post/bloom/enabled", True)
            rtx_s.set("/rtx/post/bloom/weight", 0.05)
            print(
                f"[IsaacLab] RTX configured: mode={args_cli.renderer}, spp={args_cli.spp}, "
                f"layout={args_cli.layout}, cam={cw}x{ch}, ACES+bloom=ON"
            )
        except Exception as exc:
            print(f"[Warn] Could not apply custom RTX carb.settings: {exc}")

        sim.reset()
        scene.reset()

        robot = scene["robot"]
        fco = scene["fco_c"]
        clamp = scene["clamp"]
        hotstick = scene["hotstick"]
        arc_flash = scene["arc_flash"]
        cam_ov = scene["overview_cam"]
        cam_cu = scene["closeup_cam"]
        cam_wr = scene["wrist_cam"] if args_cli.layout == "quad" else None
        cam_gn = scene["ground_cam"] if args_cli.layout == "quad" else None

        arm_ids, arm_names = robot.find_joints(list(UR10E_JOINT_NAMES), preserve_order=True)
        wrist_idx = _find_wrist_body_idx(robot)
        wrist_name = robot.body_names[wrist_idx] if hasattr(robot, "body_names") else str(wrist_idx)
        print(f"[IsaacLab] Loaded robot joints={arm_names} | wrist_body={wrist_name} (idx={wrist_idx})")

        id_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=sim.device, dtype=torch.float32)
        vel_lim = np.array(UR10E_VEL_LIMITS_RAD_S, dtype=np.float64)

        h = res.history
        n_steps = len(h["t"])
        if args_cli.max_steps > 0:
            n_steps = min(n_steps, args_cli.max_steps)

        # Replay exact 6-DOF DH joint trajectory (preserves the clearance-verified elbow-up branch).
        q_hist = np.column_stack([h[f"q{j}"][:n_steps] for j in range(6)]).astype(np.float64)
        # Precompute true FK tool axis & physical self/pedestal/bucket clearances across the trajectory.
        ax_hist = np.array([ur10e_fk(q_hist[k]).tool_axis_w for k in range(n_steps)], dtype=np.float64)
        clr_reports = [evaluate_self_and_bucket_clearance(q_hist[k]) for k in range(n_steps)]
        worst_sc = min(clr_reports, key=lambda r: r.min_clearance_m)
        max_elbow_deg = max(r.elbow_abs_deg for r in clr_reports)
        min_elbow_z = min(r.elbow_z_m for r in clr_reports)
        min_wcam_clr = min(r.wrist_cam_clearance_m for r in clr_reports)
        print(
            f"[IsaacLab] Trajectory geometry: min_self_clr={worst_sc.min_clearance_m * 1000:.1f} mm "
            f"({worst_sc.worst_pair}), max|q2|={max_elbow_deg:.1f} deg, min_elbow_z={min_elbow_z:.2f} m, "
            f"min_wrist_cam_clr={min_wcam_clr * 1000:.1f} mm"
        )
        w0_target = np.array([h["wrist_x"][0], h["wrist_y"][0], h["wrist_z"][0]], dtype=np.float64)

        # Auto-select base_link yaw offset (0 vs pi) to match UR10e USD ROS REP-199 convention.
        q_init = to_torch(robot.data.default_joint_pos).clone()
        zero_vel = torch.zeros_like(q_init)
        best_yaw_off = 0.0
        best_err = 1e9
        for yaw_off in (0.0, math.pi):
            cand = q_hist[0].copy()
            cand[0] += yaw_off
            q_init[0, arm_ids] = torch.tensor(cand, device=sim.device, dtype=torch.float32)
            write_joint_state(robot, q_init, zero_vel)
            if hasattr(sim, "forward"):
                sim.forward()
            ee_pos = to_torch(robot.data.body_pose_w)[0, wrist_idx, :3].cpu().numpy()
            err = float(np.linalg.norm(ee_pos - w0_target))
            if err < best_err:
                best_err = err
                best_yaw_off = yaw_off

        q_usd = q_hist.copy()
        q_usd[:, 0] += best_yaw_off
        # Keep shoulder_pan_joint strictly within [-2*pi, 2*pi] USD limits after applying yaw_off.
        if float(q_usd[:, 0].max()) > 2.0 * math.pi and float(q_usd[:, 0].min()) - 2.0 * math.pi >= -2.0 * math.pi:
            best_yaw_off -= 2.0 * math.pi
            q_usd[:, 0] -= 2.0 * math.pi
        elif float(q_usd[:, 0].min()) < -2.0 * math.pi and float(q_usd[:, 0].max()) + 2.0 * math.pi <= 2.0 * math.pi:
            best_yaw_off += 2.0 * math.pi
            q_usd[:, 0] += 2.0 * math.pi

        mid_idx = n_steps // 2
        w_mid_target = np.array([h["wrist_x"][mid_idx], h["wrist_y"][mid_idx], h["wrist_z"][mid_idx]], dtype=np.float64)
        q_init[0, arm_ids] = torch.tensor(q_usd[mid_idx], device=sim.device, dtype=torch.float32)
        write_joint_state(robot, q_init, zero_vel)
        if hasattr(sim, "forward"):
            sim.forward()
        mid_err = float(np.linalg.norm(to_torch(robot.data.body_pose_w)[0, wrist_idx, :3].cpu().numpy() - w_mid_target))

        # Restore exact initial pose and lock actuator targets BEFORE warm-up.
        q0_t = torch.tensor(q_usd[0], device=sim.device, dtype=torch.float32).unsqueeze(0)
        dq0_t = torch.zeros_like(q0_t)
        q_init[0, arm_ids] = q0_t[0]
        write_joint_state(robot, q_init, zero_vel)
        set_joint_pos_target(robot, q0_t, joint_ids=arm_ids)
        vel_ff_ok = set_joint_vel_target(robot, dq0_t, joint_ids=arm_ids)
        scene.write_data_to_sim()
        if hasattr(sim, "forward"):
            sim.forward()
        print(
            f"[IsaacLab] Initial alignment err: start={best_err * 1000:.2f} mm, "
            f"mid={mid_err * 1000:.2f} mm, yaw_off={math.degrees(best_yaw_off):.1f} deg, vel_ff={vel_ff_ok}"
        )

        fco_hinge = torch.tensor([[FCO_HINGE_X, FCO_PHASE_Y["C"], FCO_HINGE_Z]], device=sim.device, dtype=torch.float32)
        clamp_mount = torch.tensor([CLAMP_TARGET_POS], device=sim.device, dtype=torch.float32)
        fco_top_t = torch.tensor([FCO_C_RING_CLOSED], device=sim.device, dtype=torch.float32)
        hidden_pos = torch.tensor([[0.0, 0.0, -50.0]], device=sim.device, dtype=torch.float32)
        arc_rng = np.random.default_rng(1234)

        def _sync_kinematic_props(idx: int) -> None:
            ee_pos_w = to_torch(robot.data.body_pose_w)[:, wrist_idx, :3]
            ax_cur = ax_hist[idx]
            ax_cur_t = torch.tensor(ax_cur, device=sim.device, dtype=torch.float32).unsqueeze(0)
            stick_q = torch.tensor(axis_to_quat_xyzw(ax_cur), device=sim.device, dtype=torch.float32).unsqueeze(0)
            tip_pos_w = ee_pos_w + TOOL_LENGTH_M * ax_cur_t
            # 1. 0.82 m FRP hotstick attached at UR10e wrist, aligned with actual FK wrist +Z axis
            write_root_pose(hotstick, torch.cat([ee_pos_w, stick_q], dim=-1))
            # 2. Upright dynamic 5G operator POV camera mounted just behind/beside wrist_3_link
            if cam_wr is not None:
                w_np = ee_pos_w[0].cpu().numpy().astype(np.float64)
                t_np = w_np + TOOL_LENGTH_M * ax_cur
                sv = np.cross(ax_cur, np.array([0.0, 0.0, 1.0], dtype=np.float64))
                sv /= max(float(np.linalg.norm(sv)), 1e-6)
                uv = np.cross(sv, ax_cur)
                cam_off = -0.20 * ax_cur + 0.14 * sv + 0.11 * uv
                set_camera_look_at(cam_wr, w_np + cam_off, t_np - 0.04 * ax_cur, sim.device)
            # 2. Phase C FCO tube rotates about +Y at bottom hinge
            fco_q = torch.tensor([quat_y_rot_xyzw(math.radians(h["fco_deg"][idx]))], device=sim.device, dtype=torch.float32)
            write_root_pose(fco, torch.cat([fco_hinge, fco_q], dim=-1))
            # 3. Hotline clamp: follows hotstick tip before torque completion, remains on Phase C during retract
            stage = res.stages[idx] if idx < len(res.stages) else "done"
            if args_cli.task == "clamp_install":
                c_pos = clamp_mount if stage in ("retract", "done") else tip_pos_w
                write_root_pose(clamp, torch.cat([c_pos, id_quat], dim=-1))
            else:
                write_root_pose(clamp, torch.cat([hidden_pos, id_quat], dim=-1))
            # 4. Dynamic crackling arc-flash effect + SphereLight (buried at z=-50 m when inactive)
            if h["clamp_arcing"][idx] > 0.5 or h["fco_arcing"][idx] > 0.5:
                rq = arc_rng.normal(size=4).astype(np.float32)
                rq /= max(float(np.linalg.norm(rq)), 1e-6)
                arc_q = torch.tensor([rq.tolist()], device=sim.device, dtype=torch.float32)
                arc_pos = clamp_mount if h["clamp_arcing"][idx] > 0.5 else fco_top_t
                write_root_pose(arc_flash, torch.cat([arc_pos, arc_q], dim=-1))
            else:
                write_root_pose(arc_flash, torch.cat([hidden_pos, id_quat], dim=-1))

        def _joint_step(idx: int, hold: bool = False) -> None:
            q_des_t = torch.tensor(q_usd[idx], device=sim.device, dtype=torch.float32).unsqueeze(0)
            set_joint_pos_target(robot, q_des_t, joint_ids=arm_ids)
            if vel_ff_ok:
                if hold or idx == 0:
                    dq_t = dq0_t
                else:
                    dq_np = np.clip((q_usd[idx] - q_usd[idx - 1]) / SIM_DT, -vel_lim, vel_lim).astype(np.float32)
                    dq_t = torch.tensor(dq_np, device=sim.device, dtype=torch.float32).unsqueeze(0)
                set_joint_vel_target(robot, dq_t, joint_ids=arm_ids)

        # Warm up 30 steps to settle PhysX PD controller and RTX renderer before recording video
        for _ in range(30):
            _joint_step(0, hold=True)
            _sync_kinematic_props(0)
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)
        warmup_err = float(np.linalg.norm(to_torch(robot.data.body_pose_w)[0, wrist_idx, :3].cpu().numpy() - w0_target))

        try:
            writer = imageio.get_writer(
                out_video,
                fps=30,
                codec="libx264",
                quality=None,
                macro_block_size=16,
                output_params=["-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            )
        except TypeError:
            writer = imageio.get_writer(out_video, fps=30, quality=8, macro_block_size=16)
        kf_dir = os.path.join(OUTPUTS_DIR, "logs", "keyframes")
        os.makedirs(kf_dir, exist_ok=True)
        track_csv = os.path.join(OUTPUTS_DIR, "logs", f"isaac_{suffix}_tracking.csv")
        track_f = open(track_csv, "w", encoding="utf-8")
        track_f.write("step,t,stage,des_wx,des_wy,des_wz,sim_wx,sim_wy,sim_wz,ik_err_mm\n")
        # Save robot diagnostics (to debug joint/link alignment and tracking on Brev)
        import subprocess
        env_rev = os.environ.get("HV22KV_GIT_REV", "").strip()
        if env_rev:
            stamped_rev = env_rev
        else:
            try:
                git_rev = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
                git_dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
                stamped_rev = f"{git_rev}{'-dirty' if git_dirty else ''}"
            except Exception:
                stamped_rev = "unknown-dirty"
        diag_path = os.path.join(OUTPUTS_DIR, "logs", f"isaac_{suffix}_diag.json")
        diag_data = {
            "git_rev": stamped_rev,
            "task": args_cli.task,
            "network": args_cli.network,
            "mode": args_cli.mode,
            "replay_mode": "joint_space_pd",
            "renderer": args_cli.renderer,
            "spp": int(args_cli.spp),
            "layout": args_cli.layout,
            "cam_res": f"{cw}x{ch}",
            "resolution": args_cli.res,
            "wrist_body": wrist_name,
            "wrist_idx": wrist_idx,
            "body_names": list(getattr(robot, "body_names", [])),
            "joint_names": list(getattr(robot, "joint_names", [])),
            "yaw_off_rad": round(best_yaw_off, 6),
            "init_align_err_mm": round(best_err * 1000.0, 2),
            "mid_align_err_mm": round(mid_err * 1000.0, 2),
            "warmup_err_mm": round(warmup_err * 1000.0, 2),
            "vel_ff_enabled": bool(vel_ff_ok),
            "min_self_bucket_clr_mm": round(worst_sc.min_clearance_m * 1000.0, 2),
            "worst_self_pair": worst_sc.worst_pair,
            "max_elbow_abs_deg": round(max_elbow_deg, 2),
            "min_elbow_z_m": round(min_elbow_z, 3),
            "min_wrist_cam_clr_mm": round(min_wcam_clr * 1000.0, 2),
            "n_steps": n_steps,
        }
        with open(diag_path, "w", encoding="utf-8") as df:
            json.dump(diag_data, df, indent=2)

        kf_targets = {0: "01_start", max(1, n_steps // 2): "02_mid", max(1, n_steps - 1): "04_end"}
        arc_kf_saved = False
        ik_errs_mm = []
        frames_written = 0
        total_frames = (n_steps + 3) // 4
        t_rec_start = time.time()
        renderer_tag = "RTX PT" if args_cli.renderer == "pathtracing" else "RTX RT"
        for i in range(n_steps):
            des_w = [h["wrist_x"][i], h["wrist_y"][i], h["wrist_z"][i]]
            _joint_step(i, hold=False)
            _sync_kinematic_props(i)
            scene.write_data_to_sim()
            sim.step()
            scene.update(SIM_DT)

            sim_w = to_torch(robot.data.body_pose_w)[0, wrist_idx, :3].cpu().numpy()
            ik_err_mm = float(np.linalg.norm(sim_w - np.array(des_w)) * 1000.0)
            ik_errs_mm.append(ik_err_mm)
            st_name = res.stages[i] if i < len(res.stages) else "done"
            if i % 2 == 0 or i == n_steps - 1:
                track_f.write(
                    f"{i},{h['t'][i]:.4f},{st_name},{des_w[0]:.4f},{des_w[1]:.4f},{des_w[2]:.4f},"
                    f"{sim_w[0]:.4f},{sim_w[1]:.4f},{sim_w[2]:.4f},{ik_err_mm:.2f}\n"
                )

            is_arc_now = (h["clamp_arcing"][i] > 0.5) or (h["fco_arcing"][i] > 0.5)
            need_kf = (i in kf_targets) or (is_arc_now and not arc_kf_saved)
            if i % 4 == 0 or need_kf:
                img_ov = to_torch(cam_ov.data.output["rgb"])[0, :, :, :3].cpu().numpy()
                img_cu = to_torch(cam_cu.data.output["rgb"])[0, :, :, :3].cpu().numpy()
                if args_cli.layout == "quad":
                    img_wr = to_torch(cam_wr.data.output["rgb"])[0, :, :, :3].cpu().numpy()
                    img_gn = to_torch(cam_gn.data.output["rgb"])[0, :, :, :3].cpu().numpy()
                    mosaic = np.vstack([np.hstack([img_ov, img_cu]), np.hstack([img_wr, img_gn])])
                else:
                    mosaic = np.hstack([img_ov, img_cu])
                if not args_cli.no_hud:
                    t_now = h["t"][i]
                    is_clamp = args_cli.task == "clamp_install"
                    hud = HUDFrameData(
                        time_s=t_now,
                        task=args_cli.task,
                        stage=st_name,
                        mode=args_cli.mode,
                        network=args_cli.network,
                        min_metal_phase_m=h["min_metal_phase_m"][i],
                        min_metal_ground_m=h["min_metal_ground_m"][i],
                        e_wrist_kv_m=h["e_wrist_kv_m"][i],
                        v_phase_c_kv=h["v_phase_c_kv"][i],
                        i_phase_c_a=h["i_phase_c_a"][i],
                        i_branch_a=h["i_clamp_a"][i] if is_clamp else h["i_fco_a"][i],
                        i_leak_ua=h["i_leak_ua"][i],
                        arc_energy_j=h["clamp_arc_j"][i] if is_clamp else h["fco_arc_j"][i],
                        arcing=is_arc_now,
                        rtt_ms=h["rtt_ms"][i],
                        snr_db=h["snr_db"][i],
                        beta=h["beta"][i],
                        cbf_active=h["cbf_active"][i] > 0.5,
                        estop=res.estop_triggered and (i == n_steps - 1),
                        clamp_nm=h["clamp_nm"][i],
                        fco_deg=h["fco_deg"][i],
                        slip_active=slip_win is not None and slip_win[0] <= t_now <= slip_win[1],
                        watchdog_hold=h["watchdog_hold"][i] > 0.5,
                        video_age_ms=h["video_age_ms"][i],
                        renderer_label=renderer_tag,
                    )
                    if args_cli.layout == "quad":
                        frame = render_quad_hud_frame(mosaic, hud, bar_height=hud_bar_h)
                    else:
                        frame = render_hud_frame(mosaic, hud, bar_height=hud_bar_h)
                else:
                    frame = mosaic
                if i % 4 == 0:
                    writer.append_data(frame)
                    frames_written += 1
                    if frames_written % 40 == 0 or frames_written == total_frames:
                        print(f"[IsaacLab] Rendered frame {frames_written}/{total_frames} ({time.time() - t_rec_start:.1f}s)", flush=True)
                if i in kf_targets:
                    imageio.imwrite(os.path.join(kf_dir, f"isaac_{suffix}_{kf_targets[i]}.png"), frame)
                if is_arc_now and not arc_kf_saved:
                    imageio.imwrite(os.path.join(kf_dir, f"isaac_{suffix}_03_arc.png"), frame)
                    arc_kf_saved = True

        track_f.close()
        writer.close()
        mean_err = float(np.mean(ik_errs_mm)) if ik_errs_mm else 0.0
        max_err = float(np.max(ik_errs_mm)) if ik_errs_mm else 0.0
        diag_data["track_err_mean_mm"] = round(mean_err, 2)
        diag_data["track_err_max_mm"] = round(max_err, 2)
        diag_data["render_time_s"] = round(time.time() - t_rec_start, 2)
        with open(diag_path, "w", encoding="utf-8") as df:
            json.dump(diag_data, df, indent=2)
        print(
            f"[IsaacLab] DONE! Saved {out_video} ({frames_written} frames, {frames_written / 30.0:.1f} s, "
            f"render={time.time() - t_rec_start:.1f} s) | "
            f"PhysX track err mean={mean_err:.2f} mm, max={max_err:.2f} mm, warmup={warmup_err * 1000:.2f} mm | tracking={track_csv}"
        )


if __name__ == "__main__":
    main()
