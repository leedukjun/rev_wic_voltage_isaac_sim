"""Real-time 3-phase 22 kV distribution feeder circuit & fault simulator.

Includes:
- 110/22 kV substation Thevenin source (500 MVA, X/R = 7) + ACSR-120/19 feeder (4.5 km).
- 3-phase trunk load (~180 A/phase, cos(phi) = 0.90).
- Phase-C hot-line tap clamp branch (torque-dependent contact resistance + make/break arcing).
- Phase-C 24 kV dropout fuse cutout (FCO) branch (opening/closing arc + I^2*t fuse melting integral).
- Single-line-to-ground (SLG_C), line-to-line (LL_BC), and 3-phase (LLL) faults via symmetrical components.
- IEC 60255 Standard Inverse overcurrent relay (50/51/50N/51N) + recloser breaker.
- FRP insulated boom leakage current (uA) + arc-flash incident energy (cal/cm^2, Ralph Lee).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple

import numpy as np

from hv22kv.constants import (
    BOOM_INSULATION_DRY_OHM,
    BOOM_LEAKAGE_TRIP_A,
    BOOM_LEAKAGE_WARN_A,
    CLAMP_TORQUE_NOMINAL_NM,
    FCO_ANGLE_CLOSED_RAD,
    FCO_LATCH_BREAK_ANGLE_RAD,
    FCO_LOAD_PF,
    FCO_LOAD_VA,
    FCO_TUBE_LEN_M,
    FEEDER_LOAD_PF,
    FEEDER_LOAD_VA,
    FEEDER_UPSTREAM_KM,
    FEEDER_Z0_OHM_PER_KM,
    FEEDER_Z1_OHM_PER_KM,
    TAP_CLAMP_LOAD_VA,
    TAP_CLAMP_PF,
    V_LL_RMS_V,
    V_PHASE_RMS_V,
    Z0_SOURCE_OHM,
    Z1_SOURCE_OHM,
)


class FaultType(str, Enum):
    NONE = "none"
    SLG_C = "slg_c"    # Phase-C single-line-to-ground fault (crossarm/pole)
    LL_BC = "ll_bc"    # Phase B-C line-to-line fault
    LLL = "lll"        # Balanced 3-phase fault


class FCOState(str, Enum):
    OPEN = "open"
    ARCING = "arcing"
    CLOSED = "closed"
    BLOWN_FUSE = "blown_fuse"


@dataclass
class CircuitInput:
    dt: float
    clamp_gap_m: float = 1.0          # gap from clamp jaw to Phase-C conductor (m)
    clamp_torque_nm: float = 0.0      # hot-line clamp tightening torque (0..25 N.m)
    clamp_connected_load: bool = True # whether tap line is connected to 250 kVA load
    fco_angle_rad: float = FCO_ANGLE_CLOSED_RAD
    fco_omega_rad_s: float = 0.0
    fault_type: FaultType = FaultType.NONE
    fault_resistance_ohm: float = 1.0
    boom_insulation_ohm: float = BOOM_INSULATION_DRY_OHM
    tool_touching_live: bool = False  # whether phase voltage is applied across the aerial boom


@dataclass
class CircuitState:
    time_s: float = 0.0
    v_phase_rms_kv: Tuple[float, float, float] = (12.7, 12.7, 12.7)
    i_phase_rms_a: Tuple[float, float, float] = (180.0, 180.0, 180.0)
    i_clamp_a: float = 0.0
    i_fco_a: float = 0.0
    i_fault_a: float = 0.0
    i_boom_leakage_ua: float = 0.0
    clamp_r_contact_ohm: float = 1e9
    clamp_arcing: bool = False
    clamp_arc_energy_j: float = 0.0
    fco_state: FCOState = FCOState.CLOSED
    fco_arc_gap_m: float = 0.0
    fco_arc_energy_j: float = 0.0
    fco_arc_duration_s: float = 0.0
    fco_i2t_a2s: float = 0.0
    incident_energy_cal_cm2: float = 0.0
    relay_accumulator: float = 0.0
    relay_tripped: bool = False
    breaker_open: bool = False
    boom_leakage_warn: bool = False
    boom_leakage_trip: bool = False
    active_fault: FaultType = FaultType.NONE


def _load_impedance(s_va: float, pf: float, v_rms: float) -> complex:
    z_mag = (v_rms ** 2) / max(s_va, 1.0)
    phi = math.acos(np.clip(pf, 0.1, 1.0))
    return complex(z_mag * math.cos(phi), z_mag * math.sin(phi))


def _clamp_contact_resistance(gap_m: float, torque_nm: float) -> Tuple[float, bool]:
    """Hot-line clamp contact resistance (Ohm) and make/break arc flag."""
    if gap_m > 0.006 and torque_nm <= 0.0:
        return 1e9, False
    if gap_m > 0.0005 and torque_nm <= 0.1:
        # Pre-strike gap (< 6 mm at 12.7 kV RMS) -> small make arc
        r_arc = max(2.0, 120.0 * gap_m)
        return r_arc, True
    # Mechanical contact: Holm contact resistance decreases with tightening torque (R ~ 1/sqrt(F))
    t_frac = float(np.clip(torque_nm / CLAMP_TORQUE_NOMINAL_NM, 0.0, 1.2))
    if t_frac < 0.08:
        return 0.85, True  # not yet tight -> intermittent contact, sparking
    r_contact = 0.001 + 0.05 * ((1.0 - min(t_frac, 1.0)) ** 2)
    return r_contact, False


class Feeder22kVSimulator:
    """Real-time 22 kV grid simulator (no external dependencies)."""

    # Rotation operator a = exp(j * 120 deg)
    _A = complex(-0.5, math.sqrt(3.0) / 2.0)

    def __init__(self, fco_initially_closed: bool = True) -> None:
        self.z1_th = Z1_SOURCE_OHM + FEEDER_UPSTREAM_KM * FEEDER_Z1_OHM_PER_KM
        self.z2_th = self.z1_th
        self.z0_th = Z0_SOURCE_OHM + FEEDER_UPSTREAM_KM * FEEDER_Z0_OHM_PER_KM

        self.z_load_phase = _load_impedance(FEEDER_LOAD_VA / 3.0, FEEDER_LOAD_PF, V_PHASE_RMS_V)
        self.z_tap = _load_impedance(TAP_CLAMP_LOAD_VA, TAP_CLAMP_PF, V_PHASE_RMS_V)
        self.z_fco_load = _load_impedance(FCO_LOAD_VA, FCO_LOAD_PF, V_PHASE_RMS_V)

        # IEC Standard Inverse overcurrent relay (51) + instantaneous trip (50)
        self.relay_i_pickup_a = 320.0
        self.relay_tms = 0.15
        self.relay_inst_a = 2000.0
        self.breaker_clear_time_s = 0.08
        self._trip_delay_timer = 0.0

        # 25K FCO fuse link melting threshold (I^2 * t ~ 4500 A^2.s)
        self.fco_i2t_limit = 4500.0
        self.state = CircuitState()
        self.reset(fco_initially_closed=fco_initially_closed)

    def reset(self, fco_initially_closed: bool = True) -> CircuitState:
        self._trip_delay_timer = 0.0
        self.state = CircuitState(
            fco_state=FCOState.CLOSED if fco_initially_closed else FCOState.OPEN
        )
        # Compute 1 initial steady-state step
        self.step(
            CircuitInput(
                dt=0.0,
                fco_angle_rad=FCO_ANGLE_CLOSED_RAD if fco_initially_closed else 2.0,
            )
        )
        return self.state

    def _solve_sequence_fault(
        self, fault: FaultType, r_f: float
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (complex V_abc at pole, complex I_fault_abc, I_fault_max RMS)."""
        a = self._A
        t_sym = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]], dtype=np.complex128)
        e_a = complex(V_PHASE_RMS_V, 0.0)
        # Use Phase C as faulted phase (+120 deg relative to A)
        e_c = e_a * a
        z1, z2, z0 = self.z1_th, self.z2_th, self.z0_th
        z_f = complex(max(r_f, 0.01), 0.0)

        if fault == FaultType.SLG_C:
            i_seq_c = e_c / (z1 + z2 + z0 + 3.0 * z_f)
            i_012_c = np.array([i_seq_c, i_seq_c, i_seq_c], dtype=np.complex128)
            v_012_c = np.array([-z0 * i_seq_c, e_c - z1 * i_seq_c, -z2 * i_seq_c], dtype=np.complex128)
            i_cab = t_sym @ i_012_c
            v_cab = t_sym @ v_012_c
            # Reorder (C, A, B) -> (A, B, C)
            i_abc = np.array([i_cab[1], i_cab[2], i_cab[0]])
            v_abc = np.array([v_cab[1], v_cab[2], v_cab[0]])
            return v_abc, i_abc, float(abs(3.0 * i_seq_c))

        if fault == FaultType.LL_BC:
            i1 = e_a / (z1 + z2 + z_f)
            i_012 = np.array([0.0, i1, -i1], dtype=np.complex128)
            v_012 = np.array([0.0, e_a - z1 * i1, -z2 * (-i1)], dtype=np.complex128)
            i_abc = t_sym @ i_012
            v_abc = t_sym @ v_012
            return v_abc, i_abc, float(abs(i_abc[1]))

        if fault == FaultType.LLL:
            i1 = e_a / (z1 + z_f)
            i_012 = np.array([0.0, i1, 0.0], dtype=np.complex128)
            v_012 = np.array([0.0, e_a - z1 * i1, 0.0], dtype=np.complex128)
            return t_sym @ v_012, t_sym @ i_012, float(abs(i1))

        raise ValueError(f"Unknown fault: {fault}")

    def step(self, inp: CircuitInput) -> CircuitState:
        st = self.state
        dt = max(float(inp.dt), 0.0)
        st.time_s += dt

        if st.breaker_open:
            st.v_phase_rms_kv = (0.0, 0.0, 0.0)
            st.i_phase_rms_a = (0.0, 0.0, 0.0)
            st.i_clamp_a = 0.0
            st.i_fco_a = 0.0
            st.i_fault_a = 0.0
            st.i_boom_leakage_ua = 0.0
            st.clamp_arcing = False
            if st.fco_state == FCOState.ARCING:
                st.fco_state = FCOState.OPEN
            return st

        # 1. Base current & voltage (excluding tap clamp / FCO / fault)
        a = self._A
        e_abc = np.array([V_PHASE_RMS_V, V_PHASE_RMS_V * a * a, V_PHASE_RMS_V * a], dtype=np.complex128)
        st.active_fault = inp.fault_type

        if inp.fault_type != FaultType.NONE:
            v_abc, i_fault_abc, i_fault_mag = self._solve_sequence_fault(
                inp.fault_type, inp.fault_resistance_ohm
            )
            i_abc = i_fault_abc + v_abc / self.z_load_phase
            st.i_fault_a = i_fault_mag
        else:
            i_abc = e_abc / (self.z1_th + self.z_load_phase)
            v_abc = e_abc - self.z1_th * i_abc
            st.i_fault_a = 0.0

        v_c_mag = float(abs(v_abc[2]))

        # 2. Hot-line clamp branch (Phase C)
        r_clamp, clamp_arc = _clamp_contact_resistance(inp.clamp_gap_m, inp.clamp_torque_nm)
        st.clamp_r_contact_ohm = r_clamp
        if inp.clamp_connected_load and r_clamp < 1e8:
            z_tot = self.z_tap + r_clamp
            i_clamp_c = v_abc[2] / z_tot
            st.i_clamp_a = float(abs(i_clamp_c))
            i_abc[2] += i_clamp_c
            st.clamp_arcing = clamp_arc and st.i_clamp_a > 0.5
            if st.clamp_arcing and dt > 0.0:
                v_arc = 40.0 + 1500.0 * max(inp.clamp_gap_m, 0.0005)
                st.clamp_arc_energy_j += min(v_arc, v_c_mag) * st.i_clamp_a * dt
        else:
            st.i_clamp_a = 0.0
            st.clamp_arcing = False

        # 3. 24 kV dropout fuse cutout FCO branch (Phase C)
        arc_gap = max(0.0, 2.0 * FCO_TUBE_LEN_M * math.sin(0.5 * max(0.0, inp.fco_angle_rad - FCO_ANGLE_CLOSED_RAD)))
        st.fco_arc_gap_m = arc_gap
        # Empirical maximum sustainable arc length in air at load current I (~12.6 A)
        # L_max ~ 0.015 + 0.0035 * I (m) -> ~0.06 m at 12.6 A (with mild FCO arc-chute quenching)
        i_fco_nom = v_c_mag / abs(self.z_fco_load)
        l_extinguish = 0.020 + 0.0045 * i_fco_nom

        if st.fco_state != FCOState.BLOWN_FUSE:
            if inp.fco_angle_rad <= FCO_LATCH_BREAK_ANGLE_RAD:
                st.fco_state = FCOState.CLOSED
                r_fco = 0.005
            elif st.fco_state in (FCOState.CLOSED, FCOState.ARCING) and arc_gap < l_extinguish:
                st.fco_state = FCOState.ARCING
                r_fco = 2.0 + 1800.0 * arc_gap / max(i_fco_nom, 1.0)
            elif st.fco_state == FCOState.OPEN and arc_gap < 0.025:
                # Pre-strike when closing FCO near upper latch
                st.fco_state = FCOState.ARCING
                r_fco = 2.0 + 1800.0 * arc_gap / max(i_fco_nom, 1.0)
            else:
                st.fco_state = FCOState.OPEN
                r_fco = 1e9
        else:
            r_fco = 1e9

        if r_fco < 1e8:
            i_fco_c = v_abc[2] / (self.z_fco_load + r_fco)
            st.i_fco_a = float(abs(i_fco_c))
            i_abc[2] += i_fco_c
            if dt > 0.0:
                if st.fco_state == FCOState.ARCING:
                    v_arc = min(40.0 + 1800.0 * arc_gap, v_c_mag)
                    st.fco_arc_energy_j += v_arc * st.i_fco_a * dt
                    st.fco_arc_duration_s += dt
                # Accumulate I^2*t only when current exceeds fuse link rating (25 A)
                if st.i_fco_a > 50.0:
                    st.fco_i2t_a2s += (st.i_fco_a ** 2) * dt
                    if st.fco_i2t_a2s >= self.fco_i2t_limit:
                        st.fco_state = FCOState.BLOWN_FUSE
        else:
            st.i_fco_a = 0.0

        # 4. FRP insulated boom leakage current (uA)
        v_stress = v_c_mag if inp.tool_touching_live else 0.15 * v_c_mag
        i_leak_a = v_stress / max(inp.boom_insulation_ohm, 1e3)
        st.i_boom_leakage_ua = i_leak_a * 1e6
        st.boom_leakage_warn = i_leak_a >= BOOM_LEAKAGE_WARN_A
        st.boom_leakage_trip = i_leak_a >= BOOM_LEAKAGE_TRIP_A

        # 5. Ralph Lee arc-flash incident energy (IEEE 1584/NFPA 70E for V > 15 kV, working distance D = 0.75 m)
        # E_Lee (J/cm^2) = 2.142e6 * V_kV * I_bf_kA * (t / D_mm^2); 1 cal = 4.184 J
        if st.i_fault_a > 100.0 and dt > 0.0:
            v_kv = V_LL_RMS_V * 1e-3
            i_ka = st.i_fault_a * 1e-3
            d_mm = 750.0
            e_j_cm2 = 2.142e6 * v_kv * i_ka * (dt / (d_mm ** 2))
            st.incident_energy_cal_cm2 += e_j_cm2 / 4.184

        # 6. Update voltages/currents and 50/51 protection relay
        if inp.fault_type == FaultType.NONE:
            v_abc = e_abc - self.z1_th * i_abc

        st.v_phase_rms_kv = tuple(float(abs(v) * 1e-3) for v in v_abc)
        st.i_phase_rms_a = tuple(float(abs(i)) for i in i_abc)

        i_max = max(st.i_phase_rms_a)
        if not st.relay_tripped and dt > 0.0:
            if i_max >= self.relay_inst_a:
                st.relay_tripped = True
            elif i_max > self.relay_i_pickup_a:
                psm = i_max / self.relay_i_pickup_a
                t_op = self.relay_tms * 0.14 / max((psm ** 0.02) - 1.0, 1e-4)
                st.relay_accumulator += dt / t_op
                if st.relay_accumulator >= 1.0:
                    st.relay_tripped = True
            else:
                st.relay_accumulator = max(0.0, st.relay_accumulator - 0.5 * dt)

        if st.relay_tripped and not st.breaker_open:
            self._trip_delay_timer += dt
            if self._trip_delay_timer >= self.breaker_clear_time_s:
                st.breaker_open = True

        return st
