"""Unit and integration test suite verifying 22 kV physics, 5G, UR10e IK, and Shared Autonomy."""

from __future__ import annotations

import math
import os
import unittest

import numpy as np

from hv22kv.constants import (
    ASSETS_TEX_DIR,
    ASSETS_USD_DIR,
    BOOM_INSULATION_WET_OHM,
    CLAMP_TARGET_POS,
    CLAMP_TORQUE_NOMINAL_NM,
    CONDUCTOR_RADIUS_M,
    CONDUCTOR_YZ,
    FCO_ANGLE_CLOSED_RAD,
    FCO_ANGLE_OPEN_RAD,
    FIELD_MAP_PATH,
    MAD_QCVN_22KV_M,
    PHASE_NAMES,
    ROBOT_BASE_POS,
    TOOL_AXIS_CLAMP,
    TOOL_AXIS_FCO,
    TOOL_LENGTH_M,
    UR10E_EFFORT_LIMITS_NM,
    V_PHASE_RMS_V,
    fco_ring_pos,
)
from hv22kv.control.kinematics import (
    axis_to_quat_xyzw,
    estimate_gravity_torques_nm,
    solve_ik_tip_and_axis,
    ur10e_fk,
)
from hv22kv.control.safety_shield import ElectricalCBFSafetyShield
from hv22kv.control.shared_autonomy import ControlMode, TaskType
from hv22kv.electrical.circuit_grid import (
    CircuitInput,
    FCOState,
    FaultType,
    Feeder22kVSimulator,
)
from hv22kv.electrical.electric_field import (
    CSM3DElectricFieldSolver,
    FieldMap3D,
    MaxwellLineChargeSolver,
    flashover_probability,
    peek_corona_onset_kv_m,
)
from hv22kv.geometry import build_pole_obstacles, evaluate_clearances
from hv22kv.isaac_env.compat import look_at_quat_ros_xyzw, quat_y_rot_xyzw
from hv22kv.network.channel_5g import BidirectionalLink, NetworkProfileName
from hv22kv.simulator import EpisodeConfig, run_episode
from hv22kv.viz.hud import HUDFrameData, render_hud_frame


def _quat_xyzw_to_rot(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class TestGeometryAndConstants(unittest.TestCase):
    def test_phase_spacing_above_mad(self) -> None:
        ya, za = CONDUCTOR_YZ["A"]
        yb, zb = CONDUCTOR_YZ["B"]
        yc, zc = CONDUCTOR_YZ["C"]
        self.assertGreater(math.hypot(ya - yb, za - zb), 1.0)
        self.assertGreater(math.hypot(yc - yb, zc - zb), 1.0)
        self.assertAlmostEqual(V_PHASE_RMS_V, 22_000.0 / math.sqrt(3.0), places=3)

    def test_tool_keeps_wrist_beyond_mad_at_clamp(self) -> None:
        ax = np.array(TOOL_AXIS_CLAMP)
        ax /= np.linalg.norm(ax)
        wrist = np.array(CLAMP_TARGET_POS) - TOOL_LENGTH_M * ax
        clr = evaluate_clearances([wrist], target_phase="C")
        self.assertGreaterEqual(clr.min_any_phase_dist_m, MAD_QCVN_22KV_M)
        self.assertGreaterEqual(clr.min_ground_dist_m, MAD_QCVN_22KV_M)
        self.assertLess(np.linalg.norm(wrist - np.array(ROBOT_BASE_POS)), 1.0)

    def test_usd_assets_exist_and_valid_header(self) -> None:
        import re

        all_usd = (
            "pole_22kv.usda",
            "hotline_clamp.usda",
            "fco_fuse_tube_c.usda",
            "frp_hotstick.usda",
            "arc_flash.usda",
            "env_outdoor.usda",
            "hv22kv_full_scene.usda",
        )
        for fn in all_usd:
            p = os.path.join(ASSETS_USD_DIR, fn)
            self.assertTrue(os.path.isfile(p), f"Missing {p}")
            with open(p, "r", encoding="utf-8") as f:
                full_txt = f.read()
            self.assertTrue(full_txt.startswith("#usda 1.0"), f"{fn} bad header")
            self.assertIn('upAxis = "Z"', full_txt)
            self.assertEqual(full_txt.count("{"), full_txt.count("}"), f"{fn} unbalanced braces")
            self.assertEqual(full_txt.count("["), full_txt.count("]"), f"{fn} unbalanced brackets")
            # Verify every referenced texture file exists on disk relative to assets/usd/
            for rel in re.findall(r"@(\.\./textures/[^@]+)@", full_txt):
                resolved = os.path.normpath(os.path.join(ASSETS_USD_DIR, rel))
                self.assertTrue(os.path.isfile(resolved), f"{fn} references missing texture {resolved}")
            if fn in ("hotline_clamp.usda", "fco_fuse_tube_c.usda", "frp_hotstick.usda", "arc_flash.usda"):
                self.assertIn("PhysicsRigidBodyAPI", full_txt)
                self.assertIn("physics:diagonalInertia", full_txt)
            if fn == "pole_22kv.usda":
                self.assertIn('def Mesh "MADZone_PhaseC_Ring0"', full_txt)
                self.assertIn('def Mesh "MADZone_FCOTopC_RingX"', full_txt)
                self.assertNotIn('def Cylinder "MADZone_PhaseC"', full_txt)
                self.assertNotIn('def Sphere "MADZone_FCOTopC"', full_txt)
                self.assertIn("UsdUVTexture", full_txt)
                self.assertIn("primvars:st", full_txt)
            if fn == "arc_flash.usda":
                self.assertIn("float inputs:ior = 1.00", full_txt)
                self.assertIn('def SphereLight "ArcLight"', full_txt)
                self.assertIn('def Mesh "ArcTendril_0"', full_txt)
            if fn == "env_outdoor.usda":
                self.assertIn('def Mesh "AsphaltRoad"', full_txt)
                self.assertIn('def Mesh "NeighborPole_0"', full_txt)
                self.assertIn("UsdUVTexture", full_txt)

    def test_sky_hdr_roundtrip_firefly_free(self) -> None:
        from hv22kv.viz.textures import read_rgbe_hdr

        hdr_path = os.path.join(ASSETS_TEX_DIR, "sky_daylight.hdr")
        self.assertTrue(os.path.isfile(hdr_path), f"Missing {hdr_path}")
        hdr = read_rgbe_hdr(hdr_path)
        self.assertEqual(hdr.shape, (512, 1024, 3))
        self.assertTrue(np.all(np.isfinite(hdr)))
        self.assertGreaterEqual(float(hdr.min()), 0.0)
        self.assertLess(float(hdr.max()), 10.0)


class TestElectricField(unittest.TestCase):
    def test_maxwell_recovers_exact_phase_voltages(self) -> None:
        solver = MaxwellLineChargeSolver()
        for ph in PHASE_NAMES:
            y, z = CONDUCTOR_YZ[ph]
            v = solver.potential_phasor(np.array([[0.0, y + CONDUCTOR_RADIUS_M, z]]))[0]
            self.assertAlmostEqual(abs(v), V_PHASE_RMS_V, delta=15.0)
        # Symmetry: |E| at same offset below A and C should match
        ea = solver.field_phasor(np.array([[0.0, -1.10, 9.5]]))[0]
        ec = solver.field_phasor(np.array([[0.0, 1.10, 9.5]]))[0]
        self.assertAlmostEqual(np.linalg.norm(ea), np.linalg.norm(ec), delta=20.0)

    def test_csm_and_field_map_interpolation(self) -> None:
        csm = CSM3DElectricFieldSolver(include_grounded_structure=True)
        # E_rms near Phase C is much higher than at the UR10e base
        e_near = csm.field_rms_kv_m(np.array([[0.95, 1.10, 9.95]]))[0]
        e_base = csm.field_rms_kv_m(np.array([ROBOT_BASE_POS]))[0]
        self.assertGreater(e_near, e_base * 5.0)
        self.assertGreater(peek_corona_onset_kv_m(), 1800.0)
        self.assertLess(flashover_probability(0.75, e_local_rms_kv_m=15.0), 1e-4)
        self.assertGreater(flashover_probability(0.01), 0.99)

        if os.path.isfile(FIELD_MAP_PATH):
            fm = FieldMap3D.load(FIELD_MAP_PATH)
            e_fm = fm.query_e_rms(np.array(ROBOT_BASE_POS))
            self.assertAlmostEqual(float(e_fm), float(e_base), delta=max(1.5, 0.25 * e_base))
            grad = fm.query_e_grad(np.array([0.95, 1.30, 9.50]))
            # Gradient must point roughly toward Phase C (y < 1.30, z > 9.50)
            self.assertGreater(grad[2], 0.0)


class TestCircuitGrid(unittest.TestCase):
    def test_nominal_load_and_clamp_pickup(self) -> None:
        sim = Feeder22kVSimulator(fco_initially_closed=True)
        st0 = sim.step(CircuitInput(dt=0.01, fco_angle_rad=FCO_ANGLE_CLOSED_RAD))
        # Trunk load current ~175..185 A
        self.assertGreater(st0.i_phase_rms_a[0], 160.0)
        self.assertLess(st0.i_phase_rms_a[0], 200.0)
        self.assertGreater(st0.i_fco_a, 10.0)
        self.assertAlmostEqual(st0.i_clamp_a, 0.0, places=3)

        # Contact & torque clamp to 25 N.m -> branch current ~19 A
        st1 = sim.step(CircuitInput(dt=0.01, clamp_gap_m=0.0, clamp_torque_nm=25.0))
        self.assertGreater(st1.i_clamp_a, 16.0)
        self.assertLess(st1.clamp_r_contact_ohm, 0.005)
        self.assertFalse(st1.clamp_arcing)

    def test_short_circuit_and_relay_trip(self) -> None:
        sim = Feeder22kVSimulator()
        st = sim.step(CircuitInput(dt=0.01, fault_type=FaultType.SLG_C, fault_resistance_ohm=0.05))
        # 1LG fault at 4.5 km from 500 MVA substation ~ 3.1 kA
        self.assertGreater(st.i_fault_a, 2400.0)
        self.assertLess(st.i_fault_a, 4200.0)
        self.assertTrue(st.relay_tripped)
        for _ in range(15):
            st = sim.step(CircuitInput(dt=0.01, fault_type=FaultType.SLG_C, fault_resistance_ohm=0.05))
        self.assertTrue(st.breaker_open)
        self.assertEqual(st.i_phase_rms_a[2], 0.0)

    def test_fco_open_extinguishes_arc(self) -> None:
        sim = Feeder22kVSimulator(fco_initially_closed=True)
        for deg in np.linspace(15.0, 135.0, 60):
            st = sim.step(CircuitInput(dt=0.01, fco_angle_rad=math.radians(float(deg))))
        self.assertEqual(st.fco_state, FCOState.OPEN)
        self.assertEqual(st.i_fco_a, 0.0)
        self.assertGreater(st.fco_arc_energy_j, 0.0)


class TestNetwork5G(unittest.TestCase):
    def test_latency_ordering_and_ideal_zero_loss(self) -> None:
        ideal = BidirectionalLink(NetworkProfileName.IDEAL, seed=1)
        ideal.send_telemetry(0.0, {"x": 1}, 50.0)
        self.assertEqual(ideal.recv_telemetry(0.0), {"x": 1})
        self.assertEqual(ideal.metrics.loss_rate, 0.0)

        means = {}
        for prof in (NetworkProfileName.NR_5G_URLLC, NetworkProfileName.NR_5G_EMBB_RURAL, NetworkProfileName.LTE_4G):
            link = BidirectionalLink(prof, seed=7)
            for k in range(300):
                t = k * 0.01
                link.send_telemetry(t, k, 20.0)
                link.recv_telemetry(t)
                link.send_command(t, k, 20.0)
                link.recv_command(t)
            means[prof] = link.metrics.rtt_ms
        self.assertLess(means[NetworkProfileName.NR_5G_URLLC], means[NetworkProfileName.NR_5G_EMBB_RURAL])
        self.assertLess(means[NetworkProfileName.NR_5G_EMBB_RURAL], means[NetworkProfileName.LTE_4G])


class TestKinematicsAndControl(unittest.TestCase):
    def test_ur10e_ik_and_gravity_torque(self) -> None:
        for tgt, ax in (
            (CLAMP_TARGET_POS, TOOL_AXIS_CLAMP),
            (fco_ring_pos("C", FCO_ANGLE_CLOSED_RAD), TOOL_AXIS_FCO),
            (fco_ring_pos("C", FCO_ANGLE_OPEN_RAD), TOOL_AXIS_FCO),
        ):
            q, pe, ae = solve_ik_tip_and_axis(np.array(tgt), np.array(ax), max_iters=160)
            self.assertLess(pe, 0.002, f"IK pos err too large for {tgt}: {pe}")
            self.assertLess(ae, 0.02, f"IK axis err too large for {tgt}: {ae}")
            tau = estimate_gravity_torques_nm(q, payload_mass_kg=0.65)
            self.assertTrue(np.all(np.abs(tau) < np.array(UR10E_EFFORT_LIMITS_NM)))

    def test_quaternions_axis_and_camera(self) -> None:
        ax = np.array(TOOL_AXIS_CLAMP)
        ax /= np.linalg.norm(ax)
        r = _quat_xyzw_to_rot(axis_to_quat_xyzw(ax))
        np.testing.assert_allclose(r[:, 2], ax, atol=1e-5)

        eye = np.array([3.8, 3.4, 10.6])
        tgt = np.array([0.85, 0.95, 9.55])
        rc = _quat_xyzw_to_rot(look_at_quat_ros_xyzw(eye, tgt))
        fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
        np.testing.assert_allclose(rc[:, 2], fwd, atol=1e-5)
        self.assertLess(rc[2, 1], 0.0)  # ROS +Y points downward

        # Verify FCO rotation direction around +Y: +Z rotated by +theta -> (+sin, 0, +cos)
        ang = math.radians(135.0)
        ry = _quat_xyzw_to_rot(quat_y_rot_xyzw(ang))
        tip_local = ry @ np.array([0.0, 0.0, 0.38])
        np.testing.assert_allclose(tip_local, [0.38 * math.sin(ang), 0.0, 0.38 * math.cos(ang)], atol=1e-6)

    def test_hud_render_shape_and_div16(self) -> None:
        dual = np.full((540, 1920, 3), 42, dtype=np.uint8)
        hud = HUDFrameData(
            time_s=3.12, task="clamp_install", stage="torque", mode="shared_autonomy",
            network="5g_urllc", min_metal_phase_m=0.807, min_metal_ground_m=1.10,
            e_wrist_kv_m=3.67, v_phase_c_kv=12.60, i_phase_c_a=186.2, i_branch_a=19.0,
            i_leak_ua=24.6, arc_energy_j=93.1, arcing=True, rtt_ms=10.5, snr_db=20.2,
            beta=0.64, cbf_active=True, estop=False, clamp_nm=18.5, fco_deg=15.0, slip_active=True,
        )
        out = render_hud_frame(dual, hud)
        self.assertEqual(out.shape, (640, 1920, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape[0] % 16, 0)
        self.assertEqual(out.shape[1] % 16, 0)

        dual_hd = np.full((720, 2560, 3), 42, dtype=np.uint8)
        hud.renderer_label = "RTX PT"
        out_hd = render_hud_frame(dual_hd, hud, bar_height=128)
        self.assertEqual(out_hd.shape, (848, 2560, 3))
        self.assertEqual(out_hd.shape[0] % 16, 0)
        self.assertEqual(out_hd.shape[1] % 16, 0)

    def test_cbf_blocks_motion_into_mad(self) -> None:
        obs = build_pole_obstacles()
        shield = ElectricalCBFSafetyShield(obstacles=obs, enabled=True)
        # Place wrist right at the 0.70 m boundary below Phase C (y=1.10, z=10.10 - 0.708 = 9.392)
        wrist = np.array([0.95, 1.10, 10.10 - 0.708])
        tip = wrist + np.array([0.0, 0.0, 0.75])
        pts = np.vstack([np.array(ROBOT_BASE_POS), wrist])
        out = shield.filter_velocity(
            v_des=np.array([0.0, 0.0, 0.40]),
            tip_pos=tip,
            wrist_pos=wrist,
            metallic_keypoints=pts,
            target_phase="C",
            e_wrist_kv_m=15.0,
            e_wrist_grad=np.array([0.0, 0.0, 30.0]),
        )
        self.assertTrue(out.intervened)
        self.assertLess(out.v_safe[2], 0.05)


class TestEndToEndEpisodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if os.path.isfile(FIELD_MAP_PATH):
            cls.fmap = FieldMap3D.load(FIELD_MAP_PATH)
        else:
            cls.fmap = CSM3DElectricFieldSolver().build_field_map()

    def test_shared_autonomy_5g_completes_all_tasks_safely(self) -> None:
        for task in (TaskType.CLAMP_INSTALL, TaskType.FCO_OPEN, TaskType.FCO_CLOSE):
            cfg = EpisodeConfig(
                task=task,
                mode=ControlMode.SHARED_AUTONOMY,
                network=NetworkProfileName.NR_5G_URLLC,
                shield_enabled=True,
                seed=42,
            )
            res = run_episode(cfg, self.fmap, record_history=False)
            self.assertTrue(res.success, f"{task.value} failed: {res.summary_dict()}")
            self.assertEqual(res.fault_type, "none")
            self.assertGreaterEqual(res.min_metal_phase_dist_m, MAD_QCVN_22KV_M - 0.02, f"{task.value} MAD breach: {res.min_metal_phase_dist_m}")
            self.assertLess(res.max_joint_torque_ratio, 0.85)
        # Verify full 25 N.m clamping torque in autonomous_only mode (no IK deadband stall)
        rc = run_episode(
            EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.AUTONOMOUS_ONLY),
            self.fmap,
            record_history=False,
        )
        self.assertTrue(rc.success, f"clamp autonomous failed: {rc.summary_dict()}")
        self.assertGreaterEqual(rc.final_clamp_torque_nm, CLAMP_TORQUE_NOMINAL_NM * 0.99)

    def test_episode_history_records_exact_joint_angles(self) -> None:
        cfg = EpisodeConfig(
            task=TaskType.FCO_OPEN,
            mode=ControlMode.SHARED_AUTONOMY,
            network=NetworkProfileName.NR_5G_URLLC,
            shield_enabled=True,
            seed=42,
        )
        res = run_episode(cfg, self.fmap, record_history=True)
        h = res.history
        n = len(h["t"])
        self.assertGreater(n, 50)
        for j in range(6):
            self.assertIn(f"q{j}", h)
            self.assertEqual(len(h[f"q{j}"]), n)
        for idx in (0, n // 2, n - 1):
            q = np.array([h[f"q{j}"][idx] for j in range(6)], dtype=np.float64)
            fk = ur10e_fk(q, base_pos=ROBOT_BASE_POS, tool_length=TOOL_LENGTH_M)
            np.testing.assert_allclose(fk.wrist_pos_w, [h["wrist_x"][idx], h["wrist_y"][idx], h["wrist_z"][idx]], atol=1e-6)

    def test_wet_boom_triggers_estop(self) -> None:
        cfg = EpisodeConfig(
            task=TaskType.CLAMP_INSTALL,
            boom_insulation_ohm=BOOM_INSULATION_WET_OHM,
            shield_enabled=True,
        )
        res = run_episode(cfg, self.fmap, record_history=False)
        self.assertTrue(res.estop_triggered)
        self.assertEqual(res.estop_reason, "boom_leakage_trip")
        self.assertGreater(res.max_i_boom_leakage_ua, 100.0)


if __name__ == "__main__":
    unittest.main()
