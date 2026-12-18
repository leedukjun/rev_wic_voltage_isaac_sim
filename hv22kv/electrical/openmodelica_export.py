"""Export OpenModelica (.mo) model and FMI 2.0 FMU adapter (via FMPy) for the 22 kV feeder.

When `openmodelica` (`omc`) is installed:
    cd data/modelica
    omc build_fmu.mos
    # Generates HV22kVFeeder.fmu for co-simulation with Isaac Lab via `FMUFeederAdapter`.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

from hv22kv.constants import (
    BOOM_INSULATION_DRY_OHM,
    FEEDER_LOAD_PF,
    FEEDER_LOAD_VA,
    FEEDER_UPSTREAM_KM,
    FEEDER_Z1_OHM_PER_KM,
    GRID_FREQ_HZ,
    MODELICA_DIR,
    V_LL_RMS_V,
    V_PHASE_RMS_V,
    Z1_SOURCE_OHM,
)
from hv22kv.electrical.circuit_grid import CircuitInput, CircuitState, Feeder22kVSimulator


def export_modelica_project(out_dir: str = MODELICA_DIR) -> Tuple[str, str]:
    """Generate HV22kVFeeder.mo (standard Modelica 3.x) and build_fmu.mos script."""
    os.makedirs(out_dir, exist_ok=True)
    mo_path = os.path.join(out_dir, "HV22kVFeeder.mo")
    mos_path = os.path.join(out_dir, "build_fmu.mos")

    r_th = Z1_SOURCE_OHM.real + FEEDER_UPSTREAM_KM * FEEDER_Z1_OHM_PER_KM.real
    l_th = (Z1_SOURCE_OHM.imag + FEEDER_UPSTREAM_KM * FEEDER_Z1_OHM_PER_KM.imag) / (2.0 * 3.141592653589793 * GRID_FREQ_HZ)
    z_load = (V_PHASE_RMS_V ** 2) / (FEEDER_LOAD_VA / 3.0)
    r_load = z_load * FEEDER_LOAD_PF
    l_load = z_load * ((1.0 - FEEDER_LOAD_PF ** 2) ** 0.5) / (2.0 * 3.141592653589793 * GRID_FREQ_HZ)

    mo = f"""model HV22kVFeeder
  "Phase-C + equivalent 3-phase 22 kV EVN feeder co-simulation FMU (50 Hz)"
  parameter Real V_ll_rms = {V_LL_RMS_V:.1f} "Line-to-line RMS voltage [V]";
  parameter Real V_ph_rms = {V_PHASE_RMS_V:.3f} "Phase RMS voltage [V]";
  parameter Real f_grid = {GRID_FREQ_HZ:.1f} "Grid frequency [Hz]";
  parameter Real R_th = {r_th:.4f} "Upstream Thevenin resistance [Ohm]";
  parameter Real L_th = {l_th:.6f} "Upstream Thevenin inductance [H]";
  parameter Real R_load = {r_load:.3f} "Feeder load resistance per phase [Ohm]";
  parameter Real L_load = {l_load:.5f} "Feeder load inductance per phase [H]";
  parameter Real R_tap = 581.0 "Phase-C tap branch resistance [Ohm]";
  parameter Real R_fco_load = 928.0 "Phase-C FCO load resistance [Ohm]";

  input Real r_clamp(start = 1e9) "Hot-line clamp contact resistance [Ohm]";
  input Real r_fco(start = 0.005) "FCO tube resistance [Ohm]";
  input Real r_fault(start = 1e9) "Shunt fault resistance at pole [Ohm]";
  input Real r_boom(start = {BOOM_INSULATION_DRY_OHM:.1f}) "FRP boom insulation resistance [Ohm]";
  input Real breaker_closed(start = 1.0) "1 = closed, 0 = open";

  output Real v_pole_c_rms(start = {V_PHASE_RMS_V:.3f}) "Pole Phase-C RMS voltage [V]";
  output Real i_feeder_c_rms(start = 180.0) "Upstream Phase-C RMS current [A]";
  output Real i_clamp_rms(start = 0.0) "Clamp branch RMS current [A]";
  output Real i_fco_rms(start = 12.6) "FCO branch RMS current [A]";
  output Real i_leak_ua(start = 25.0) "FRP boom leakage current [uA]";

  Real y_eq "Equivalent admittance magnitude [S]";
  Real z_eq "Equivalent impedance magnitude [Ohm]";
  constant Real pi = 3.141592653589793;
  Real x_th;
  Real x_load;
equation
  x_th = 2.0 * pi * f_grid * L_th;
  x_load = 2.0 * pi * f_grid * L_load;
  y_eq = 1.0 / sqrt(R_load^2 + x_load^2)
       + 1.0 / (R_tap + max(r_clamp, 1e-4))
       + 1.0 / (R_fco_load + max(r_fco, 1e-4))
       + 1.0 / max(r_fault, 0.01);
  z_eq = 1.0 / max(y_eq, 1e-9);
  i_feeder_c_rms = breaker_closed * V_ph_rms / sqrt((R_th + z_eq)^2 + x_th^2);
  v_pole_c_rms = i_feeder_c_rms * z_eq;
  i_clamp_rms = v_pole_c_rms / (R_tap + max(r_clamp, 1e-4));
  i_fco_rms = v_pole_c_rms / (R_fco_load + max(r_fco, 1e-4));
  i_leak_ua = 1e6 * v_pole_c_rms / max(r_boom, 1e3);
end HV22kVFeeder;
"""
    with open(mo_path, "w", encoding="utf-8") as f:
        f.write(mo)

    mos = (
        'loadFile("HV22kVFeeder.mo"); getErrorString();\n'
        'buildModelFMU(HV22kVFeeder, version="2.0", fmuType="cs", fileNamePrefix="HV22kVFeeder");\n'
        'getErrorString();\n'
    )
    with open(mos_path, "w", encoding="utf-8") as f:
        f.write(mos)
    return mo_path, mos_path


class FMUFeederAdapter:
    """Wrapper that automatically uses an FMI 2.0 FMU via `fmpy` if available, otherwise falls back to `Feeder22kVSimulator`."""

    def __init__(self, fmu_path: Optional[str] = None, fco_initially_closed: bool = True) -> None:
        self.fallback = Feeder22kVSimulator(fco_initially_closed=fco_initially_closed)
        self.fmu_active = False
        self._fmu = None
        self._vrs = {}
        self._unzipdir = None
        if fmu_path and os.path.isfile(fmu_path):
            try:
                from fmpy import extract, read_model_description
                from fmpy.fmi2 import FMU2Slave

                md = read_model_description(fmu_path)
                self._vrs = {v.name: v.valueReference for v in md.modelVariables}
                self._unzipdir = extract(fmu_path)
                self._fmu = FMU2Slave(
                    guid=md.guid,
                    unzipDirectory=self._unzipdir,
                    modelIdentifier=md.coSimulation.modelIdentifier,
                    instanceName="hv22kv_feeder",
                )
                self._fmu.instantiate()
                self._fmu.setupExperiment(startTime=0.0)
                self._fmu.enterInitializationMode()
                self._fmu.exitInitializationMode()
                self.fmu_active = True
            except Exception:
                self.fmu_active = False

    def step(self, inp: CircuitInput) -> CircuitState:
        st = self.fallback.step(inp)
        if self.fmu_active and self._fmu is not None and inp.dt > 0.0:
            r_fault = inp.fault_resistance_ohm if inp.fault_type.value != "none" else 1e9
            r_fco = 0.005 if st.fco_state.value == "closed" else 1e9
            self._fmu.setReal(
                [self._vrs["r_clamp"], self._vrs["r_fco"], self._vrs["r_fault"], self._vrs["r_boom"], self._vrs["breaker_closed"]],
                [st.clamp_r_contact_ohm, r_fco, r_fault, inp.boom_insulation_ohm, 0.0 if st.breaker_open else 1.0],
            )
            self._fmu.doStep(currentCommunicationPoint=st.time_s - inp.dt, communicationStepSize=inp.dt)
            vals = self._fmu.getReal([self._vrs["v_pole_c_rms"], self._vrs["i_feeder_c_rms"]])
            # Map voltage/current from FMU onto Phase C
            va, vb, _ = st.v_phase_rms_kv
            ia, ib, _ = st.i_phase_rms_a
            st.v_phase_rms_kv = (va, vb, float(vals[0] * 1e-3))
            st.i_phase_rms_a = (ia, ib, float(vals[1]))
        return st

    def close(self) -> None:
        if self._fmu is not None:
            try:
                self._fmu.terminate()
                self._fmu.freeInstance()
            except Exception:
                pass
            self._fmu = None
