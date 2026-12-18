"""Unit and integration test suite verifying 22 kV physics, 5G, UR10e IK, and Shared Autonomy."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import unittest

import numpy as np

from hv22kv.constants import (
    ASSETS_CAD_DIR,
    ASSETS_CC0_DIR,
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
    MAD_QCVN_NO_BARRIER_22KV_M,
    PHASE_NAMES,
    ROBOT_BASE_POS,
    TOOL_AXIS_CLAMP,
    TOOL_AXIS_FCO,
    TOOL_LENGTH_M,
    UR10E_EFFORT_LIMITS_NM,
    UR10E_HOME_Q,
    V_PHASE_RMS_V,
    fco_ring_pos,
)
from hv22kv.control.kinematics import (
    UR10E_ELBOW_SAFE_MAX_DEG,
    axis_to_quat_xyzw,
    estimate_gravity_torques_nm,
    evaluate_self_and_bucket_clearance,
    solve_ik_tip_and_axis,
    ur10e_fk,
)
from hv22kv.control.safety_shield import ElectricalCBFSafetyShield
from hv22kv.control.shared_autonomy import (
    MATCHED_TORQUE_RATE_NM_S,
    MATCHED_TRACKING_GAIN_P,
    ControlMode,
    NoisyHumanOperator,
    TaskType,
)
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
from hv22kv.viz.hud import HUDFrameData, render_hud_frame, render_quad_hud_frame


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
            # Verify every referenced texture, CAD .usdc, and CC0 model file exists relative to assets/usd/
            for rel in re.findall(r"@(\.\./(?:textures|cad|cc0_models)/[^@]+)@", full_txt):
                resolved = os.path.normpath(os.path.join(ASSETS_USD_DIR, rel))
                self.assertTrue(os.path.isfile(resolved), f"{fn} references missing asset {resolved}")
            if fn in ("hotline_clamp.usda", "fco_fuse_tube_c.usda", "frp_hotstick.usda", "arc_flash.usda"):
                self.assertIn("PhysicsRigidBodyAPI", full_txt)
                self.assertIn("physics:kinematicEnabled = true", full_txt)
                self.assertIn("physics:diagonalInertia", full_txt)
            if fn == "hotline_clamp.usda" and os.path.isfile(os.path.join(ASSETS_CAD_DIR, "hotline_clamp.usdc")):
                self.assertIn("prepend references = @../cad/hotline_clamp.usdc@", full_txt)
            if fn == "fco_fuse_tube_c.usda" and os.path.isfile(os.path.join(ASSETS_CAD_DIR, "fco_fuse_tube_c.usdc")):
                self.assertIn("prepend references = @../cad/fco_fuse_tube_c.usdc@", full_txt)
            if fn == "pole_22kv.usda":
                self.assertIn('def Mesh "MADZone_PhaseC_Ring0"', full_txt)
                self.assertIn('def Mesh "MADZone_FCOTopC_RingX"', full_txt)
                self.assertNotIn('def Cylinder "MADZone_PhaseC"', full_txt)
                self.assertNotIn('def Sphere "MADZone_FCOTopC"', full_txt)
                self.assertIn("UsdUVTexture", full_txt)
                self.assertIn("primvars:st", full_txt)
                if os.path.isfile(os.path.join(ASSETS_CAD_DIR, "bucket_truck.usdc")):
                    self.assertIn("prepend references = @../cad/bucket_truck.usdc@", full_txt)
                    self.assertIn("instanceable = true", full_txt)
            if fn == "arc_flash.usda":
                self.assertIn("float inputs:ior = 1.00", full_txt)
                self.assertIn('def SphereLight "ArcLight"', full_txt)
                self.assertIn('def Mesh "ArcTendril_0"', full_txt)
                self.assertIn('def Cylinder "ArcSpark_0"', full_txt)
            if fn == "env_outdoor.usda":
                self.assertIn('def Mesh "AsphaltRoad"', full_txt)
                self.assertIn('def Mesh "NeighborPole_0"', full_txt)
                self.assertIn('def Mesh "FoliageCards_A"', full_txt)
                self.assertIn('def Mesh "DistantHills"', full_txt)
                self.assertIn("float inputs:opacityThreshold = 0.45", full_txt)
                self.assertNotIn("TreeCrownA", full_txt)
                self.assertIn("UsdUVTexture", full_txt)
                manifest_p = os.path.join(ASSETS_CC0_DIR, "manifest.json")
                has_cc0_trees = False
                if os.path.isfile(manifest_p):
                    with open(manifest_p, "r", encoding="utf-8") as mf:
                        mdata = json.load(mf)
                    has_cc0_trees = any(k in mdata for k in ("island_tree_01", "island_tree_02"))
                if has_cc0_trees:
                    self.assertIn('def Xform "Tree_CC0_0"', full_txt)
                else:
                    self.assertIn('def Mesh "TreeTrunks"', full_txt)

    def test_env_outdoor_cc0_manifest_instancing(self) -> None:
        from scripts.generate_assets import write_env_outdoor_usd

        mock_sizes = {
            "island_tree_01": [6.0, 5.8, 10.0],
            "island_tree_02": [5.5, 5.2, 9.5],
            "street_lamp_01": [0.8, 0.8, 4.0],
            "concrete_road_barrier": [2.4, 0.6, 0.85],  # longer along X -> rotated 90 deg to align with Y
            "modular_chainlink_fence": [0.1, 3.0, 2.0],  # longer along Y -> rotated 90 deg to align with X
            "power_box_01": [0.9, 0.5, 1.4],
            "utility_box_01": [0.8, 0.4, 1.3],
            "fire_hydrant": [0.4, 0.4, 0.8],
        }
        with tempfile.TemporaryDirectory() as tmp:
            cc0_dir = os.path.join(tmp, "cc0_models")
            os.makedirs(cc0_dir)
            manifest = {}
            for aid, sz in mock_sizes.items():
                aligned = f"{aid}_aligned.usda"
                with open(os.path.join(cc0_dir, aligned), "w", encoding="utf-8") as af:
                    af.write('#usda 1.0\n(\n    defaultPrim = "Asset"\n    upAxis = "Z"\n)\ndef Xform "Asset" {}\n')
                manifest[aid] = {"aligned": aligned, "up_axis": "Y", "mpu": 1.0, "size_xyz": sz}
            with open(os.path.join(cc0_dir, "manifest.json"), "w", encoding="utf-8") as mf:
                json.dump(manifest, mf)
            out_usda = os.path.join(tmp, "env_outdoor.usda")
            write_env_outdoor_usd(out_usda, cc0_dir=cc0_dir)
            with open(out_usda, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertEqual(txt.count("{"), txt.count("}"))
            self.assertEqual(txt.count("["), txt.count("]"))
            self.assertIn('def Xform "StreetLamp_CC0_0"', txt)
            self.assertNotIn('StreetLightMast_0', txt)
            tree_names = re.findall(r'def Xform "(Tree_CC0_\d+)"', txt)
            self.assertGreaterEqual(len(tree_names), 28)
            self.assertNotIn('def Mesh "TreeTrunks"', txt)
            self.assertIn('def Mesh "FoliageCards_A"', txt)  # low roadside shrubs retained
            for prim in ("RoadBarrier_CC0_0", "RoadBarrier_CC0_1", "FenceS_CC0_0", "FenceN_CC0_0",
                         "PowerBox_CC0_0", "UtilityBox_CC0_0", "FireHydrant_CC0_0", "FireHydrant_CC0_1"):
                self.assertIn(f'def Xform "{prim}"', txt)
            # Check barrier & fence auto-yaw to align longer horizontal axis (Y and X respectively)
            for prim in ("RoadBarrier_CC0_0", "FenceS_CC0_0"):
                m = re.search(rf'def Xform "{prim}"[\s\S]*?rotateXYZ = \(([0-9., -]+)\)', txt)
                self.assertIsNotNone(m, f"Missing rotateXYZ on {prim}")
                self.assertEqual(m.group(1), "0.0, 0.0, 90.0")
            # Every referenced aligned file exists in mock cc0_dir
            for rel in re.findall(r"@\.\./cc0_models/([^@]+)@", txt):
                self.assertTrue(os.path.isfile(os.path.join(cc0_dir, rel)))
            # GroundUpCam sightline exclusion box must contain zero CC0 trees
            for m in re.finditer(r'def Xform "Tree_CC0_\d+"[\s\S]*?translate = \(([^)]+)\)', txt):
                tx, ty, _ = (float(v) for v in m.group(1).split(","))
                self.assertFalse(ty > 10.0 and -12.0 < tx < 2.0 and ty < 24.0, f"Tree obstructs GroundCam: ({tx}, {ty})")

    def test_sky_hdr_roundtrip_firefly_free(self) -> None:
        from hv22kv.viz.textures import read_rgbe_hdr

        hdr_path = os.path.join(ASSETS_TEX_DIR, "sky_daylight.hdr")
        self.assertTrue(os.path.isfile(hdr_path), f"Missing {hdr_path}")
        hdr = read_rgbe_hdr(hdr_path)
        self.assertEqual(hdr.ndim, 3)
        self.assertEqual(hdr.shape[2], 3)
        self.assertEqual(hdr.shape[1], hdr.shape[0] * 2)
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

        quad = np.full((1080, 1920, 3), 42, dtype=np.uint8)
        out_q = render_quad_hud_frame(quad, hud, bar_height=120)
        self.assertEqual(out_q.shape, (1200, 1920, 3))
        self.assertEqual(out_q.shape[0] % 16, 0)
        self.assertEqual(out_q.shape[1] % 16, 0)

    def test_cbf_blocks_motion_into_mad(self) -> None:
        self.assertAlmostEqual(MAD_QCVN_22KV_M, 0.60, places=4)
        self.assertAlmostEqual(MAD_QCVN_NO_BARRIER_22KV_M, 1.00, places=4)
        obs = build_pole_obstacles()
        shield = ElectricalCBFSafetyShield(obstacles=obs, enabled=True)
        # Place wrist outer shell (r = 0.052 m) right at the 0.60 m boundary below Phase C (y=1.10, z=10.10)
        # Center is 0.668 m (> 0.60 m), yet outer shell is at ~0.608 m (must be blocked by capsule CBF!).
        r_shell = 0.052
        wrist = np.array([0.95, 1.10, 10.10 - (MAD_QCVN_22KV_M + r_shell + CONDUCTOR_RADIUS_M + 0.008)])
        tip = wrist + np.array([0.0, 0.0, 0.75])
        pts = np.vstack([np.array(ROBOT_BASE_POS), wrist])
        caps = [("wrist3", wrist - np.array([0.0, 0.0, 0.08]), wrist, r_shell)]
        out = shield.filter_velocity(
            v_des=np.array([0.0, 0.0, 0.40]),
            tip_pos=tip,
            wrist_pos=wrist,
            metallic_keypoints=pts,
            target_phase="C",
            e_wrist_kv_m=15.0,
            e_wrist_grad=np.array([0.0, 0.0, 30.0]),
            metallic_capsules=caps,
        )
        self.assertTrue(out.intervened)
        self.assertLess(out.v_safe[2], 0.05)

    def test_human_and_fsm_gains_matched_and_reaction_delay(self) -> None:
        op = NoisyHumanOperator(seed=1)
        op.reset()
        self.assertAlmostEqual(op.gain_p, MATCHED_TRACKING_GAIN_P, places=6)
        self.assertGreaterEqual(op.reaction_time_s, 0.15)
        self.assertGreater(MATCHED_TORQUE_RATE_NM_S, 0.0)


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
            self.assertEqual(res.mad_violation_steps, 0, f"{task.value} outer-shell MAD violations: {res.mad_violation_steps}")
            self.assertGreaterEqual(res.min_metal_phase_dist_m, MAD_QCVN_22KV_M, f"{task.value} shell MAD breach: {res.min_metal_phase_dist_m}")
            self.assertGreater(res.min_metal_center_phase_dist_m, res.min_metal_phase_dist_m + 0.03)
            self.assertGreater(res.mad_1m_violation_steps, 0)  # 0.82 m stick does not meet Table 1.1 (1.00 m)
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

    def test_all_demo_trajectories_collision_free_and_elbow_up(self) -> None:
        home_sc = evaluate_self_and_bucket_clearance(np.array(UR10E_HOME_Q))
        self.assertGreater(home_sc.min_clearance_m, 0.01, f"Home posture clips: {home_sc}")
        self.assertGreater(home_sc.elbow_z_m, ROBOT_BASE_POS[2] + 0.05)

        cases = (
            (TaskType.CLAMP_INSTALL, ControlMode.SHARED_AUTONOMY, NetworkProfileName.NR_5G_URLLC, False),
            (TaskType.FCO_OPEN, ControlMode.SHARED_AUTONOMY, NetworkProfileName.NR_5G_URLLC, False),
            (TaskType.FCO_CLOSE, ControlMode.SHARED_AUTONOMY, NetworkProfileName.NR_5G_URLLC, False),
            (TaskType.CLAMP_INSTALL, ControlMode.TELEOP_ONLY, NetworkProfileName.LTE_4G, True),
        )
        for task, mode, net, slip in cases:
            cfg = EpisodeConfig(
                task=task,
                mode=mode,
                network=net,
                shield_enabled=True,
                slip_window_s=(0.8, 3.0) if slip else None,
                slip_vec_m_s=(-0.25, -0.75, 0.65) if slip else (0.0, 0.0, 0.0),
                seed=42,
            )
            res = run_episode(cfg, self.fmap, record_history=True)
            self.assertTrue(res.success, f"{task.value} failed: {res.summary_dict()}")
            h = res.history
            for k in range(len(h["t"])):
                q = np.array([h[f"q{j}"][k] for j in range(6)], dtype=np.float64)
                sc = evaluate_self_and_bucket_clearance(q)
                self.assertGreater(
                    sc.min_clearance_m,
                    0.015,
                    f"{task.value} (slip={slip}) self/pedestal/bucket clip at t={h['t'][k]:.2f}s: {sc}",
                )
                self.assertLessEqual(
                    sc.elbow_abs_deg,
                    UR10E_ELBOW_SAFE_MAX_DEG,
                    f"{task.value} elbow over-folded at t={h['t'][k]:.2f}s: {sc.elbow_abs_deg:.1f} deg",
                )
                self.assertGreater(
                    sc.elbow_z_m,
                    ROBOT_BASE_POS[2],
                    f"{task.value} elbow dipped below pedestal top at t={h['t'][k]:.2f}s: {sc.elbow_z_m:.3f} m",
                )
                self.assertGreater(
                    sc.wrist_cam_clearance_m,
                    0.04,
                    f"{task.value} wrist camera obstructed at t={h['t'][k]:.2f}s: {sc.wrist_cam_clearance_m:.3f} m",
                )

    def test_mad_violation_marks_episode_failed_and_blackout_holds(self) -> None:
        # 1. Slip with CBF disabled breaches outer-shell 0.60 m and MUST return success=False
        r_bad = run_episode(
            EpisodeConfig(
                task=TaskType.CLAMP_INSTALL,
                mode=ControlMode.TELEOP_ONLY,
                network=NetworkProfileName.LTE_4G,
                shield_enabled=False,
                slip_window_s=(0.8, 3.0),
                slip_vec_m_s=(-0.25, -0.75, 0.65),
            ),
            self.fmap,
            record_history=False,
        )
        self.assertGreater(r_bad.mad_violation_steps, 0)
        self.assertFalse(r_bad.success, "Episode with MAD violations must not be marked success=True")

        # 2. Total 2.0 s RF blackout in shared_autonomy MUST halt motion (not continue at 92%!)
        r_blk = run_episode(
            EpisodeConfig(
                task=TaskType.CLAMP_INSTALL,
                mode=ControlMode.SHARED_AUTONOMY,
                network=NetworkProfileName.NR_5G_EMBB_RURAL,
                blackout_window_s=(1.5, 3.5),
            ),
            self.fmap,
            record_history=True,
        )
        self.assertGreaterEqual(r_blk.watchdog_hold_steps, 190)
        h = r_blk.history
        ts = np.array(h["t"])
        tip = np.column_stack([h["tip_x"], h["tip_y"], h["tip_z"]])
        mask = (ts >= 1.55) & (ts <= 3.50)
        disp_mm = float(np.linalg.norm(tip[mask][-1] - tip[mask][0]) * 1e3)
        self.assertLess(disp_mm, 1.0, f"Robot drifted {disp_mm:.2f} mm during RF blackout")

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
