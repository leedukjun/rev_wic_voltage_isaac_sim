#!/usr/bin/env python3
"""Run the 22 kV co-simulation benchmark suite on CPU (zero Brev cost).

Evaluates:
1. Canonical single-seed matrix (seed=42): 3 tasks x 4 networks x 3 modes = 36 runs.
   Primary 5G profile: `5g_embb_rural` (public 5G NR) vs `4g_lte` baseline.
   `5g_urllc` (private 5G slice) and `ideal` are included as reference upper bounds.
   `autonomous_only` (local rule-based FSM, no remote loop) is a local reference baseline.
2. Paired multi-seed benchmark (default `--seeds 30`): 3 tasks x 4 networks x 2 remote modes = 720 runs
   (using matched human/FSM tracking gain, 200 ms human reaction time, 30 fps UL video FIFO stream,
   latency-based speed derating, and fail-safe hold on watchdog/video loss).
3. Deterministic safety stress tests (6 scenarios):
   - `slip_cbf_off`    : 4G LTE hand slip, CBF OFF (verifies outer-shell violation -> success=False)
   - `slip_cbf_on`     : 4G LTE hand slip, CBF ON (teleop)
   - `slip_5g_cbf_on`  : Public 5G stronger hand slip near Phase C, CBF ON (verifies active CBF hold >= 0.60 m)
   - `slip_shared`     : 4G LTE hand slip, shared autonomy + CBF ON
   - `wet_boom_trip`   : Wet FRP boom (60 MOhm -> leakage > 100 uA -> E-STOP)
   - `link_loss_hold`  : Public 5G 2.0 s total RF blackout in shared autonomy (verifies 0 mm drift hold)
4. Randomized slip stress test (default `--random-slips 72`):
   Random slip vectors biased toward Phase C / FCO / pole across public 5G & 4G LTE with CBF ON,
   measuring outer metallic shell clearance against QCVN 25:2025/BCT Table 1.3 (0.60 m).

Outputs:
- `outputs/logs/benchmark_summary.json` & `.csv` (36 canonical + 6 stress tests)
- `outputs/logs/benchmark_multiseed.json` (metadata + 720-run stats + paired comparisons + 72-slip stats)
- `outputs/logs/trace_<task>_5g_embb_shared.csv`
- Plots in `outputs/plots/`
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import (
    BLIND_TRAVEL_BUDGET_M,
    BOOM_INSULATION_WET_OHM,
    DATA_DIR,
    FIELD_MAP_PATH,
    MAD_IEEE516_22KV_M,
    MAD_QCVN_22KV_M,
    MAD_QCVN_NO_BARRIER_22KV_M,
    OUTPUTS_DIR,
    TOOL_LENGTH_M,
)
from hv22kv.control.shared_autonomy import (
    MATCHED_TORQUE_RATE_NM_S,
    MATCHED_TRACKING_GAIN_P,
    ControlMode,
    TaskType,
)
from hv22kv.electrical.electric_field import CSM3DElectricFieldSolver, FieldMap3D
from hv22kv.network.channel_5g import NetworkProfileName
from hv22kv.simulator import EpisodeConfig, EpisodeResult, run_episode

_WORKER_FMAP: Optional[FieldMap3D] = None


def _worker_init(fmap_path: str) -> None:
    global _WORKER_FMAP
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_FMAP = FieldMap3D.load(fmap_path)


def _worker_run(cfg: EpisodeConfig) -> Dict[str, Any]:
    assert _WORKER_FMAP is not None
    res = run_episode(cfg, _WORKER_FMAP, record_history=False)
    d = res.summary_dict()
    d["seed"] = cfg.seed
    return d


def _git_metadata() -> Tuple[str, bool]:
    try:
        rev = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", ROOT, "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return rev, dirty
    except Exception:
        return "unknown", True


def _sionna_backend(lut_path: str) -> str:
    if not os.path.isfile(lut_path):
        return "missing"
    try:
        d = np.load(lut_path, allow_pickle=True)
        return str(d["backend"].item()) if "backend" in d else "unknown"
    except Exception:
        return "unreadable"


def _save_trace_csv(res: EpisodeResult, path: str) -> None:
    if not res.history:
        return
    keys = list(res.history.keys())
    n = len(res.history[keys[0]])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([res.history[k][i] for k in keys])


def _plot_trace(res: EpisodeResult, title: str, out_png: str) -> None:
    h = res.history
    t = np.array(h["t"])
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.2), dpi=135)

    axes[0, 0].plot(t, h["min_metal_phase_m"], label="Outer shell -> Phase (m)", lw=2)
    axes[0, 0].plot(t, h["min_metal_ground_m"], label="Outer shell -> Ground (m)", lw=1.6, ls="--")
    axes[0, 0].axhline(MAD_QCVN_22KV_M, color="red", ls=":", lw=1.8, label=f"QCVN 25 T1.3 ({MAD_QCVN_22KV_M:.2f} m)")
    axes[0, 0].axhline(MAD_QCVN_NO_BARRIER_22KV_M, color="gray", ls="-.", lw=1.2, label=f"QCVN 25 T1.1 ({MAD_QCVN_NO_BARRIER_22KV_M:.2f} m)")
    axes[0, 0].set_ylabel("Distance (m)")
    axes[0, 0].set_title("Electrical Clearance (UR10e Outer Metallic Shell)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    ax_e = axes[0, 1]
    ax_e.plot(t, h["e_wrist_kv_m"], color="darkorange", label="E_wrist RMS (kV/m)", lw=2)
    ax_e.set_ylabel("E_wrist (kV/m)", color="darkorange")
    ax_i = ax_e.twinx()
    if res.config.task == TaskType.CLAMP_INSTALL:
        ax_i.plot(t, h["i_clamp_a"], color="navy", label="I_clamp (A)", lw=1.6)
    else:
        ax_i.plot(t, h["i_fco_a"], color="navy", label="I_fco (A)", lw=1.6)
    ax_i.set_ylabel("Branch current (A)", color="navy")
    ax_e.set_title("Wrist Electric Field & Phase C Branch Current")
    ax_e.grid(True, alpha=0.3)

    axes[1, 0].plot(t, h["video_age_ms"], color="purple", lw=1.5, label="UL video age (ms)")
    axes[1, 0].plot(t, h["rtt_ms"], color="slateblue", lw=1.2, ls="--", label="State RTT (ms)")
    ax_b = axes[1, 0].twinx()
    ax_b.plot(t, h["beta"], color="teal", lw=1.7, label="beta (FSM assist)")
    ax_b.plot(t, h["speed_cap_ratio"], color="goldenrod", lw=1.3, ls=":", label="speed cap ratio")
    ax_b.set_ylim(0, 1.08)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Delay / Age (ms)", color="purple")
    ax_b.set_ylabel("beta / speed cap", color="teal")
    axes[1, 0].set_title("Link/Video Delay, Speed Derating & FSM Assist Beta")
    axes[1, 0].legend(loc="upper left", fontsize=7.5)
    ax_b.legend(loc="upper right", fontsize=7.5)
    axes[1, 0].grid(True, alpha=0.3)

    if res.config.task == TaskType.CLAMP_INSTALL:
        axes[1, 1].plot(t, h["clamp_nm"], color="green", lw=2, label="Clamp torque (N.m)")
        axes[1, 1].set_ylabel("Torque (N.m)")
    else:
        axes[1, 1].plot(t, h["fco_deg"], color="green", lw=2, label="FCO angle (deg)")
        axes[1, 1].set_ylabel("FCO tube angle (deg)")
    ax_a = axes[1, 1].twinx()
    arc_key = "clamp_arc_j" if res.config.task == TaskType.CLAMP_INSTALL else "fco_arc_j"
    ax_a.plot(t, h[arc_key], color="crimson", lw=1.5, ls="--", label="Arc energy (J)")
    ax_a.set_ylabel("Arc energy (J)", color="crimson")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_title("Task Progress & Switching Arc Energy")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _plot_multiseed(agg: Dict[str, Dict[str, Dict[str, Any]]], n_seeds: int, out_png: str) -> None:
    nets = ["ideal", "5g_urllc", "5g_embb_rural", "4g_lte"]
    labels = ["Ideal\n(ref)", "5G URLLC\n(private ref)", "5G Public\n(eMBB)", "4G LTE\n(baseline)"]
    modes = ["teleop_only", "shared_autonomy"]
    mode_labels = {"teleop_only": "Teleop only", "shared_autonomy": "Shared (FSM assist)"}
    colors = {"teleop_only": "#d95f02", "shared_autonomy": "#1b9e77"}
    x = np.arange(len(nets))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=135)
    for m_idx, mode in enumerate(modes):
        d_mean, d_std, s_mean, s_std = [], [], [], []
        for net in nets:
            st = agg[net][mode]
            d_mean.append(st["dur_ok_mean_s"] or 0.0)
            d_std.append(st["dur_ok_std_s"] or 0.0)
            s_mean.append(st["shell_min_mean_m"])
            s_std.append(st["shell_min_std_m"])
        off = (m_idx - 0.5) * width
        axes[0].bar(x + off, d_mean, width, yerr=d_std, capsize=3, label=mode_labels[mode], color=colors[mode])
        axes[1].bar(x + off, s_mean, width, yerr=s_std, capsize=3, label=mode_labels[mode], color=colors[mode])

    axes[0].set_ylabel("Completion time on OK runs (s)")
    axes[0].set_title(f"Completion Time ({n_seeds} seeds x 3 tasks, mean +/- std)")
    axes[1].axhline(MAD_QCVN_22KV_M, color="red", ls=":", lw=1.6, label=f"QCVN 25 T1.3 ({MAD_QCVN_22KV_M:.2f} m)")
    axes[1].set_ylim(0.50, 0.85)
    axes[1].set_ylabel("Min outer-shell -> phase distance (m)")
    axes[1].set_title("Min Metallic Shell Clearance to Live Phase")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _aggregate_multiseed(ms_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    nets = ["ideal", "5g_urllc", "5g_embb_rural", "4g_lte"]
    modes = ["teleop_only", "shared_autonomy"]
    agg: Dict[str, Any] = {}
    for net in nets:
        agg[net] = {}
        for mode in modes:
            sub = [r for r in ms_rows if r["network"] == net and r["mode"] == mode]
            ok = [r for r in sub if r["success"]]
            durs = [float(r["duration_s"]) for r in ok]
            shells = [float(r["min_metal_phase_m"]) for r in sub]
            ctrs = [float(r["min_metal_center_phase_m"]) for r in sub]
            arcs = [float(r["clamp_arc_j"] if r["task"] == "clamp_install" else r["fco_arc_j"]) for r in sub]
            agg[net][mode] = {
                "n": len(sub),
                "ok": len(ok),
                "mad_viol_runs": sum(1 for r in sub if int(r["mad_violation_steps"]) > 0),
                "pass_1m_runs": sum(1 for r in sub if r["pass_qcvn_t1_1_1m"]),
                "self_coll_runs": sum(1 for r in sub if int(r["self_collision_steps"]) > 0),
                "dur_ok_mean_s": round(float(np.mean(durs)), 3) if durs else None,
                "dur_ok_std_s": round(float(np.std(durs)), 3) if durs else None,
                "shell_min_mean_m": round(float(np.mean(shells)), 4),
                "shell_min_std_m": round(float(np.std(shells)), 4),
                "shell_min_worst_m": round(float(np.min(shells)), 4),
                "center_min_mean_m": round(float(np.mean(ctrs)), 4),
                "arc_mean_j": round(float(np.mean(arcs)), 2),
                "rtt_mean_ms": round(float(np.mean([float(r["mean_rtt_ms"]) for r in sub])), 2),
                "video_age_mean_ms": round(float(np.mean([float(r["mean_video_age_ms"]) for r in sub])), 2),
                "loop_delay_mean_ms": round(float(np.mean([float(r["mean_loop_delay_ms"]) for r in sub])), 2),
                "speed_cap_mean": round(float(np.mean([float(r["mean_speed_cap_ratio"]) for r in sub])), 3),
                "beta_mean": round(float(np.mean([float(r["mean_beta"]) for r in sub])), 3),
                "watchdog_holds_total": sum(int(r["watchdog_hold_steps"]) for r in sub),
            }

    def _paired(net_a: str, net_b: str, mode: str) -> Dict[str, Any]:
        by_key_a = {(r["task"], r["seed"]): r for r in ms_rows if r["network"] == net_a and r["mode"] == mode}
        by_key_b = {(r["task"], r["seed"]): r for r in ms_rows if r["network"] == net_b and r["mode"] == mode}
        keys = sorted(set(by_key_a) & set(by_key_b))
        faster_a = 0
        both_ok = 0
        dur_diffs = []
        closer_b = 0
        shell_diffs_mm = []
        for k in keys:
            ra, rb = by_key_a[k], by_key_b[k]
            if ra["success"] and rb["success"]:
                both_ok += 1
                dd = float(rb["duration_s"]) - float(ra["duration_s"])
                dur_diffs.append(dd)
                if ra["duration_s"] < rb["duration_s"]:
                    faster_a += 1
            ds_mm = (float(ra["min_metal_phase_m"]) - float(rb["min_metal_phase_m"])) * 1e3
            shell_diffs_mm.append(ds_mm)
            if rb["min_metal_phase_m"] < ra["min_metal_phase_m"]:
                closer_b += 1
        return {
            "pairs_total": len(keys),
            "pairs_both_ok": both_ok,
            f"{net_a}_faster_count": faster_a,
            "mean_time_saved_s": round(float(np.mean(dur_diffs)), 3) if dur_diffs else None,
            f"{net_b}_closer_to_wire_count": closer_b,
            "mean_extra_shell_margin_mm": round(float(np.mean(shell_diffs_mm)), 2) if shell_diffs_mm else None,
        }

    paired = {
        "5g_public_vs_4g_lte_teleop": _paired("5g_embb_rural", "4g_lte", "teleop_only"),
        "5g_public_vs_4g_lte_shared": _paired("5g_embb_rural", "4g_lte", "shared_autonomy"),
        "5g_urllc_vs_5g_public_teleop": _paired("5g_urllc", "5g_embb_rural", "teleop_only"),
        "5g_urllc_vs_5g_public_shared": _paired("5g_urllc", "5g_embb_rural", "shared_autonomy"),
    }
    return agg, paired


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HV22kV co-simulation CPU benchmark suite.")
    parser.add_argument("--seeds", type=int, default=30, help="Paired seeds per (task, network, remote_mode) (default: 30 -> 720 runs).")
    parser.add_argument("--random-slips", type=int, default=72, help="Number of randomized slip stress runs with CBF ON (default: 72).")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 10), help="Parallel worker processes.")
    args = parser.parse_args()

    logs_dir = os.path.join(OUTPUTS_DIR, "logs")
    plots_dir = os.path.join(OUTPUTS_DIR, "plots")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    if os.path.isfile(FIELD_MAP_PATH):
        fmap = FieldMap3D.load(FIELD_MAP_PATH)
    else:
        print("[Info] Building CSM 3D field map on the fly...")
        fmap = CSM3DElectricFieldSolver().build_field_map()
        os.makedirs(DATA_DIR, exist_ok=True)
        fmap.save(FIELD_MAP_PATH)

    sionna_lut = os.path.join(DATA_DIR, "sionna_5g_lut.npz")
    lut_arg = sionna_lut if os.path.isfile(sionna_lut) else None
    lut_backend = _sionna_backend(sionna_lut)
    git_rev, git_dirty = _git_metadata()

    tasks = [TaskType.CLAMP_INSTALL, TaskType.FCO_OPEN, TaskType.FCO_CLOSE]
    nets = [NetworkProfileName.IDEAL, NetworkProfileName.NR_5G_URLLC, NetworkProfileName.NR_5G_EMBB_RURAL, NetworkProfileName.LTE_4G]
    modes = [ControlMode.TELEOP_ONLY, ControlMode.SHARED_AUTONOMY, ControlMode.AUTONOMOUS_ONLY]

    # 1. Canonical 36-scenario single-seed matrix (seed=42)
    rows: List[Dict[str, Any]] = []
    print(f"{'Task':<14} {'Net':<14} {'Mode':<16} {'OK':<5} {'Dur':>5} {'Shell':>6} {'Ctr':>6} {'ArcJ':>6} {'RTT':>5} {'Vid':>4} {'Cap':>4} {'Beta':>4} {'CBF':>3} {'MADv':>4}")
    print("-" * 116)
    canon_cfgs = [
        EpisodeConfig(task=t, mode=m, network=n, shield_enabled=True, seed=42, sionna_lut_path=lut_arg)
        for t in tasks for n in nets for m in modes
    ]
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_worker_init, initargs=(FIELD_MAP_PATH,)) as ex:
        canon_results = list(ex.map(_worker_run, canon_cfgs))

    for cfg, d in zip(canon_cfgs, canon_results):
        d["tag"] = "main"
        rows.append(d)
        arc = d["clamp_arc_j"] if cfg.task == TaskType.CLAMP_INSTALL else d["fco_arc_j"]
        print(
            f"{cfg.task.value:<14} {cfg.network.value:<14} {cfg.mode.value:<16} {str(d['success']):<5} "
            f"{d['duration_s']:5.2f} {d['min_metal_phase_m']:6.3f} {d['min_metal_center_phase_m']:6.3f} "
            f"{arc:6.1f} {d['mean_rtt_ms']:5.1f} {d['mean_video_age_ms']:4.0f} {d['mean_speed_cap_ratio']:4.2f} "
            f"{d['mean_beta']:4.2f} {d['cbf_interventions']:3d} {d['mad_violation_steps']:4d}"
        )

    # Save canonical 5G public (eMBB) shared-autonomy traces & plots
    for task in tasks:
        res = run_episode(
            EpisodeConfig(task=task, mode=ControlMode.SHARED_AUTONOMY, network=NetworkProfileName.NR_5G_EMBB_RURAL, shield_enabled=True, seed=42, sionna_lut_path=lut_arg),
            fmap,
            record_history=True,
        )
        _save_trace_csv(res, os.path.join(logs_dir, f"trace_{task.value}_5g_embb_shared.csv"))
        if task in (TaskType.CLAMP_INSTALL, TaskType.FCO_OPEN):
            _plot_trace(
                res,
                f"{task.value.upper()} | Public 5G eMBB | Shared (FSM Assist) + Outer-Shell CBF",
                os.path.join(plots_dir, f"trace_{task.value}_5g_embb.png"),
            )

    # 2. Deterministic safety stress tests (6 scenarios)
    print("\n--- SAFETY STRESS TESTS ---")
    stress_cases = [
        ("slip_cbf_off", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.TELEOP_ONLY, network=NetworkProfileName.LTE_4G, shield_enabled=False, slip_window_s=(0.8, 3.0), slip_vec_m_s=(-0.25, -0.75, 0.65))),
        ("slip_cbf_on", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.TELEOP_ONLY, network=NetworkProfileName.LTE_4G, shield_enabled=True, slip_window_s=(0.8, 3.0), slip_vec_m_s=(-0.25, -0.75, 0.65))),
        ("slip_5g_cbf_on", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.TELEOP_ONLY, network=NetworkProfileName.NR_5G_EMBB_RURAL, shield_enabled=True, slip_window_s=(1.8, 4.5), slip_vec_m_s=(-0.20, -0.95, 0.85))),
        ("slip_shared", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.SHARED_AUTONOMY, network=NetworkProfileName.LTE_4G, shield_enabled=True, slip_window_s=(0.8, 3.0), slip_vec_m_s=(-0.25, -0.75, 0.65))),
        ("wet_boom_trip", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.SHARED_AUTONOMY, network=NetworkProfileName.NR_5G_EMBB_RURAL, shield_enabled=True, boom_insulation_ohm=BOOM_INSULATION_WET_OHM)),
        ("link_loss_hold", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.SHARED_AUTONOMY, network=NetworkProfileName.NR_5G_EMBB_RURAL, shield_enabled=True, blackout_window_s=(1.5, 3.5))),
    ]
    blackout_disp_mm = None
    for tag, scfg in stress_cases:
        sres = run_episode(scfg, fmap, record_history=(tag == "link_loss_hold"))
        sd = sres.summary_dict()
        sd["seed"] = scfg.seed
        sd["tag"] = tag
        if tag == "link_loss_hold":
            h = sres.history
            ts = np.array(h["t"])
            tip = np.column_stack([h["tip_x"], h["tip_y"], h["tip_z"]])
            mask = (ts >= 1.55) & (ts <= 3.50)
            blackout_disp_mm = round(float(np.linalg.norm(tip[mask][-1] - tip[mask][0]) * 1e3), 3) if mask.any() else -1.0
            sd["blackout_disp_mm"] = blackout_disp_mm
        else:
            sd["blackout_disp_mm"] = None
        rows.append(sd)
        extra = f" blackout_disp={blackout_disp_mm:.2f}mm" if tag == "link_loss_hold" else ""
        print(
            f"{tag:<15} ok={str(sres.success):<5} estop={sres.estop_triggered}({sres.estop_reason}) "
            f"shell={sres.min_metal_phase_dist_m:.3f}m madv={sres.mad_violation_steps:<3d} "
            f"leak={sres.max_i_boom_leakage_ua:5.1f}uA cbf={sres.cbf_interventions:<3d} wd={sres.watchdog_hold_steps:<3d}{extra}"
        )

    for r in rows:
        r.setdefault("blackout_disp_mm", None)

    json_path = os.path.join(logs_dir, "benchmark_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    csv_path = os.path.join(logs_dir, "benchmark_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 3. Paired multi-seed benchmark (n_seeds x 3 tasks x 4 networks x 2 remote modes)
    remote_modes = [ControlMode.TELEOP_ONLY, ControlMode.SHARED_AUTONOMY]
    ms_cfgs = [
        EpisodeConfig(task=t, mode=m, network=n, shield_enabled=True, seed=sd, sionna_lut_path=lut_arg)
        for sd in range(1, args.seeds + 1)
        for t in tasks
        for n in nets
        for m in remote_modes
    ]
    print(f"\n>>> Running paired multi-seed benchmark: {len(ms_cfgs)} episodes ({args.seeds} seeds, {args.workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_worker_init, initargs=(FIELD_MAP_PATH,)) as ex:
        ms_rows = list(ex.map(_worker_run, ms_cfgs, chunksize=4))
    agg, paired = _aggregate_multiseed(ms_rows)
    print(f"{'Net':<14} {'Mode':<16} {'OK':>7} {'Dur_OK(s)':>14} {'ShellMin(m)':>14} {'Worst(m)':>8} {'MADvRuns':>8} {'Loop(ms)':>8} {'Cap':>5} {'Beta':>5}")
    for net in ("ideal", "5g_urllc", "5g_embb_rural", "4g_lte"):
        for mode in ("teleop_only", "shared_autonomy"):
            st = agg[net][mode]
            ds = f"{st['dur_ok_mean_s']:.2f}+/-{st['dur_ok_std_s']:.2f}" if st["dur_ok_mean_s"] is not None else "n/a"
            ss = f"{st['shell_min_mean_m']:.4f}+/-{st['shell_min_std_m']:.4f}"
            print(f"{net:<14} {mode:<16} {st['ok']:>3d}/{st['n']:<3d} {ds:>14} {ss:>14} {st['shell_min_worst_m']:8.3f} {st['mad_viol_runs']:>8d} {st['loop_delay_mean_ms']:8.1f} {st['speed_cap_mean']:5.2f} {st['beta_mean']:5.2f}")
    print("Paired 5G public vs 4G LTE (teleop):", paired["5g_public_vs_4g_lte_teleop"])
    print("Paired 5G public vs 4G LTE (shared):", paired["5g_public_vs_4g_lte_shared"])

    # 4. Randomized slip stress test (outer-shell MAD verification with CBF ON)
    rng = np.random.default_rng(2025)
    rslip_cfgs: List[EpisodeConfig] = []
    for i in range(args.random_slips):
        task = tasks[i % len(tasks)]
        net = NetworkProfileName.NR_5G_EMBB_RURAL if (i % 2 == 0) else NetworkProfileName.LTE_4G
        # Direction biased toward energized Phase C / FCO (-X, -Y, +Z for clamp; -X, -Y for FCO)
        v = np.array([
            float(rng.uniform(-0.85, 0.10)),
            float(rng.uniform(-0.95, -0.25)),
            float(rng.uniform(0.15, 0.90) if task == TaskType.CLAMP_INSTALL else rng.uniform(-0.20, 0.65)),
        ])
        mag = float(rng.uniform(0.55, 0.95))
        v = v / max(float(np.linalg.norm(v)), 1e-6) * mag
        t_start = float(rng.uniform(0.8, 2.6))
        rslip_cfgs.append(
            EpisodeConfig(
                task=task,
                mode=ControlMode.TELEOP_ONLY,
                network=net,
                shield_enabled=True,
                seed=1000 + i,
                slip_window_s=(t_start, t_start + 2.2),
                slip_vec_m_s=(float(v[0]), float(v[1]), float(v[2])),
                sionna_lut_path=lut_arg,
            )
        )
    print(f"\n>>> Running {len(rslip_cfgs)} randomized slip stress tests (CBF ON, outer shell >= {MAD_QCVN_22KV_M:.2f} m)...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_worker_init, initargs=(FIELD_MAP_PATH,)) as ex:
        rslip_rows = list(ex.map(_worker_run, rslip_cfgs, chunksize=4))
    rslip_breaches_060 = sum(1 for r in rslip_rows if float(r["min_metal_phase_m"]) < MAD_QCVN_22KV_M or float(r["min_metal_ground_m"]) < MAD_QCVN_22KV_M)
    rslip_breaches_070 = sum(1 for r in rslip_rows if float(r["min_metal_phase_m"]) < 0.70)
    rslip_worst_shell = min(float(r["min_metal_phase_m"]) for r in rslip_rows) if rslip_rows else 0.0
    rslip_cbf_active = sum(1 for r in rslip_rows if int(r["cbf_interventions"]) > 0)
    rslip_summary = {
        "n": len(rslip_rows),
        "breaches_below_0_60m_shell": rslip_breaches_060,
        "below_0_70m_shell_ref": rslip_breaches_070,
        "worst_shell_phase_m": round(rslip_worst_shell, 4),
        "runs_with_cbf_active": rslip_cbf_active,
        "self_collision_runs": sum(1 for r in rslip_rows if int(r["self_collision_steps"]) > 0),
    }
    print("Random slip summary:", rslip_summary)

    ms_payload = {
        "metadata": {
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_rev": git_rev,
            "git_dirty": git_dirty,
            "field_map_source": fmap.source,
            "sionna_lut_backend": lut_backend,
            "tool_length_m": TOOL_LENGTH_M,
            "mad_active_qcvn25_t1_3_m": MAD_QCVN_22KV_M,
            "mad_no_barrier_qcvn25_t1_1_m": MAD_QCVN_NO_BARRIER_22KV_M,
            "mad_ieee516_m": MAD_IEEE516_22KV_M,
            "matched_tracking_gain_p": MATCHED_TRACKING_GAIN_P,
            "matched_torque_rate_nm_s": MATCHED_TORQUE_RATE_NM_S,
            "human_reaction_time_s": 0.20,
            "video_stream_fps": 30.0,
            "video_codec_delay_ms": 25.0,
            "blind_travel_budget_m": BLIND_TRAVEL_BUDGET_M,
            "n_seeds": args.seeds,
            "n_multiseed_runs": len(ms_rows),
        },
        "aggregate": agg,
        "paired": paired,
        "random_slips": rslip_summary,
    }
    ms_path = os.path.join(logs_dir, "benchmark_multiseed.json")
    with open(ms_path, "w", encoding="utf-8") as f:
        json.dump(ms_payload, f, indent=2)

    _plot_multiseed(agg, args.seeds, os.path.join(plots_dir, "benchmark_comparison.png"))
    print(f"\n[Done] Saved {json_path}, {csv_path}, {ms_path}, and plots in {plots_dir}")


if __name__ == "__main__":
    main()
