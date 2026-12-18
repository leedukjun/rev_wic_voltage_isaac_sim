#!/usr/bin/env python3
"""Run the full 22 kV co-simulation benchmark suite on CPU (zero Brev cost).

Compares:
- 3 tasks: clamp_install, fco_open, fco_close
- 4 network profiles: ideal, 5g_urllc, 5g_embb_rural, 4g_lte
- 3 control modes: teleop_only, shared_autonomy, autonomous_only
- Safety stress-test scenarios:
  1) Severe operator hand slip toward Phase C / pole (CBF ON vs CBF OFF)
  2) Wet/dusty FRP boom (60 MOhm -> leakage > 100 uA -> E-STOP)

Outputs:
- `outputs/logs/benchmark_summary.json` & `.csv`
- `outputs/logs/trace_<task>_5g_urllc_shared.csv`
- 3 plots in `outputs/plots/`
"""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import (
    BOOM_INSULATION_WET_OHM,
    DATA_DIR,
    FIELD_MAP_PATH,
    MAD_QCVN_22KV_M,
    OUTPUTS_DIR,
)
from hv22kv.control.shared_autonomy import ControlMode, TaskType
from hv22kv.electrical.electric_field import CSM3DElectricFieldSolver, FieldMap3D
from hv22kv.network.channel_5g import NetworkProfileName
from hv22kv.simulator import EpisodeConfig, EpisodeResult, run_episode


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

    axes[0, 0].plot(t, h["min_metal_phase_m"], label="Min metal -> Phase (m)", lw=2)
    axes[0, 0].plot(t, h["min_metal_ground_m"], label="Min metal -> Ground (m)", lw=1.6, ls="--")
    axes[0, 0].axhline(MAD_QCVN_22KV_M, color="red", ls=":", lw=1.8, label="MAD QCVN 0.70 m")
    axes[0, 0].set_ylabel("Distance (m)")
    axes[0, 0].set_title("Electrical Clearance (UR10e Metallic Parts)")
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

    axes[1, 0].plot(t, h["rtt_ms"], color="purple", lw=1.5, label="RTT (ms)")
    ax_b = axes[1, 0].twinx()
    ax_b.plot(t, h["beta"], color="teal", lw=1.8, label="beta (AI authority)")
    ax_b.set_ylim(0, 1.05)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("RTT (ms)", color="purple")
    ax_b.set_ylabel("beta", color="teal")
    axes[1, 0].set_title("5G/4G Latency & Shared Autonomy Arbitration Factor")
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


def _plot_comparison(rows: List[Dict[str, object]], out_png: str) -> None:
    nets = ["ideal", "5g_urllc", "5g_embb_rural", "4g_lte"]
    modes = ["teleop_only", "shared_autonomy", "autonomous_only"]
    colors = {"teleop_only": "#d95f02", "shared_autonomy": "#1b9e77", "autonomous_only": "#7570b3"}
    x = np.arange(len(nets))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=135)
    for m_idx, mode in enumerate(modes):
        errs = []
        durs = []
        for net in nets:
            sub = [r for r in rows if r["network"] == net and r["mode"] == mode and r.get("tag") == "main"]
            errs.append(np.mean([float(r["mean_track_err_mm"]) for r in sub]) if sub else 0.0)
            durs.append(np.mean([float(r["duration_s"]) for r in sub]) if sub else 0.0)
        axes[0].bar(x + (m_idx - 1) * width, errs, width, label=mode, color=colors[mode])
        axes[1].bar(x + (m_idx - 1) * width, durs, width, label=mode, color=colors[mode])

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["Ideal", "5G URLLC", "5G eMBB", "4G LTE"])
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean tracking error (mm)")
    axes[0].set_title("Tracking Accuracy by Network & Control Mode")
    axes[1].set_ylabel("Mean completion time (s)")
    axes[1].set_title("Completion Time (Mean Across 3 Tasks)")
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    logs_dir = os.path.join(OUTPUTS_DIR, "logs")
    plots_dir = os.path.join(OUTPUTS_DIR, "plots")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    if os.path.isfile(FIELD_MAP_PATH):
        fmap = FieldMap3D.load(FIELD_MAP_PATH)
    else:
        print("[Info] Building field map on the fly...")
        fmap = CSM3DElectricFieldSolver().build_field_map()
        os.makedirs(DATA_DIR, exist_ok=True)
        fmap.save(FIELD_MAP_PATH)

    sionna_lut = os.path.join(DATA_DIR, "sionna_5g_lut.npz")
    lut_arg = sionna_lut if os.path.isfile(sionna_lut) else None

    rows: List[Dict[str, object]] = []
    tasks = [TaskType.CLAMP_INSTALL, TaskType.FCO_OPEN, TaskType.FCO_CLOSE]
    nets = [NetworkProfileName.IDEAL, NetworkProfileName.NR_5G_URLLC, NetworkProfileName.NR_5G_EMBB_RURAL, NetworkProfileName.LTE_4G]
    modes = [ControlMode.TELEOP_ONLY, ControlMode.SHARED_AUTONOMY, ControlMode.AUTONOMOUS_ONLY]

    print(f"{'Task':<14} {'Net':<14} {'Mode':<16} {'OK':<4} {'Dur':>5} {'MinPh':>6} {'Ew':>6} {'ArcJ':>6} {'RTT':>5} {'Beta':>5} {'CBF':>4} {'MADv':>4}")
    print("-" * 102)
    for task in tasks:
        for net in nets:
            for mode in modes:
                save_hist = (net == NetworkProfileName.NR_5G_URLLC and mode == ControlMode.SHARED_AUTONOMY)
                cfg = EpisodeConfig(task=task, mode=mode, network=net, shield_enabled=True, seed=42, sionna_lut_path=lut_arg)
                res = run_episode(cfg, fmap, record_history=save_hist)
                d = res.summary_dict()
                d["tag"] = "main"
                rows.append(d)
                arc = res.clamp_arc_energy_j if task == TaskType.CLAMP_INSTALL else res.fco_arc_energy_j
                print(
                    f"{task.value:<14} {net.value:<14} {mode.value:<16} {str(res.success):<4} "
                    f"{res.duration_s:5.2f} {res.min_metal_phase_dist_m:6.3f} {res.max_e_wrist_kv_m:6.1f} "
                    f"{arc:6.2f} {res.mean_rtt_ms:5.1f} {res.mean_beta:5.2f} {res.cbf_interventions:4d} {res.mad_violation_steps:4d}"
                )
                if save_hist:
                    _save_trace_csv(res, os.path.join(logs_dir, f"trace_{task.value}_5g_urllc_shared.csv"))
                    if task in (TaskType.CLAMP_INSTALL, TaskType.FCO_OPEN):
                        _plot_trace(
                            res,
                            f"{task.value.upper()} | 5G URLLC | Shared Autonomy + CBF (22 kV EVN)",
                            os.path.join(plots_dir, f"trace_{task.value}_5g_urllc.png"),
                        )

    # Safety stress tests
    print("\n--- SAFETY STRESS TESTS ---")
    stress_cases = [
        ("slip_cbf_off", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.TELEOP_ONLY, network=NetworkProfileName.LTE_4G, shield_enabled=False, slip_window_s=(0.8, 3.0), slip_vec_m_s=(-0.25, -0.75, 0.65))),
        ("slip_cbf_on", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.TELEOP_ONLY, network=NetworkProfileName.LTE_4G, shield_enabled=True, slip_window_s=(0.8, 3.0), slip_vec_m_s=(-0.25, -0.75, 0.65))),
        ("slip_shared", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.SHARED_AUTONOMY, network=NetworkProfileName.LTE_4G, shield_enabled=True, slip_window_s=(0.8, 3.0), slip_vec_m_s=(-0.25, -0.75, 0.65))),
        ("wet_boom_trip", EpisodeConfig(task=TaskType.CLAMP_INSTALL, mode=ControlMode.SHARED_AUTONOMY, network=NetworkProfileName.NR_5G_URLLC, shield_enabled=True, boom_insulation_ohm=BOOM_INSULATION_WET_OHM)),
    ]
    for tag, scfg in stress_cases:
        sres = run_episode(scfg, fmap, record_history=False)
        sd = sres.summary_dict()
        sd["tag"] = tag
        rows.append(sd)
        print(
            f"{tag:<14} ok={sres.success} estop={sres.estop_triggered}({sres.estop_reason}) "
            f"min_metal_ph={sres.min_metal_phase_dist_m:.3f}m mad_viol={sres.mad_violation_steps} "
            f"leak={sres.max_i_boom_leakage_ua:.1f}uA cbf={sres.cbf_interventions}"
        )

    # Save JSON & CSV summary
    json_path = os.path.join(logs_dir, "benchmark_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    csv_path = os.path.join(logs_dir, "benchmark_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    comp_png = os.path.join(plots_dir, "benchmark_comparison.png")
    _plot_comparison(rows, comp_png)
    print(f"\n[Done] Saved {json_path}, {csv_path}, and plots in {plots_dir}")


if __name__ == "__main__":
    main()
