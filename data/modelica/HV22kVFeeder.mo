model HV22kVFeeder
  "Phase-C + equivalent 3-phase 22 kV EVN feeder co-simulation FMU (50 Hz)"
  parameter Real V_ll_rms = 22000.0 "Line-to-line RMS voltage [V]";
  parameter Real V_ph_rms = 12701.706 "Phase RMS voltage [V]";
  parameter Real f_grid = 50.0 "Grid frequency [Hz]";
  parameter Real R_th = 1.2349 "Upstream Thevenin resistance [Ohm]";
  parameter Real L_th = 0.008279 "Upstream Thevenin inductance [H]";
  parameter Real R_load = 63.499 "Feeder load resistance per phase [Ohm]";
  parameter Real L_load = 0.09789 "Feeder load inductance per phase [H]";
  parameter Real R_tap = 581.0 "Phase-C tap branch resistance [Ohm]";
  parameter Real R_fco_load = 928.0 "Phase-C FCO load resistance [Ohm]";

  input Real r_clamp(start = 1e9) "Hot-line clamp contact resistance [Ohm]";
  input Real r_fco(start = 0.005) "FCO tube resistance [Ohm]";
  input Real r_fault(start = 1e9) "Shunt fault resistance at pole [Ohm]";
  input Real r_boom(start = 500000000.0) "FRP boom insulation resistance [Ohm]";
  input Real breaker_closed(start = 1.0) "1 = closed, 0 = open";

  output Real v_pole_c_rms(start = 12701.706) "Pole Phase-C RMS voltage [V]";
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
