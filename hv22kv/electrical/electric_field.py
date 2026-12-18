"""Physically accurate 3D electrostatic field solver for a 22 kV pole.

Includes 3 layers:
1. MaxwellLineChargeSolver: Maxwell potential coefficient matrix P with ground-plane image (z = 0).
2. CSM3DElectricFieldSolver: Charge Simulation Method (CSM) adding grounded
   induced charges (V = 0) on the BTLT spun-concrete pole body and 2 steel crossarms.
3. FieldMap3D: precomputed 3D grid (.npz) + trilinear interpolation (NumPy CPU & PyTorch GPU)
   + gradient dE/dx for the CBF safety barrier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from hv22kv.constants import (
    AIR_BREAKDOWN_STP_KV_M,
    AIR_PRESSURE_KPA,
    AIR_REL_HUMIDITY,
    AIR_TEMP_C,
    CONDUCTOR_RADIUS_M,
    CONDUCTOR_ROUGHNESS_M0,
    CONDUCTOR_YZ,
    EPS0,
    FCO_XARM_LEN_Y,
    FCO_XARM_X,
    FCO_XARM_Z,
    FIELD_GRID_MAX,
    FIELD_GRID_MIN,
    FIELD_GRID_SHAPE,
    GRID_OMEGA,
    MAIN_XARM_LEN_Y,
    MAIN_XARM_X,
    MAIN_XARM_Z,
    PHASE_ANGLES_RAD,
    PHASE_NAMES,
    POLE_HEIGHT_M,
    POLE_R_BASE_M,
    POLE_R_TOP_M,
    V_PHASE_RMS_V,
)


def air_density_factor(
    temp_c: float = AIR_TEMP_C, pressure_kpa: float = AIR_PRESSURE_KPA
) -> float:
    """Relative air density factor delta per IEC 60060-1 (reference 20 C, 101.325 kPa)."""
    return (pressure_kpa / 101.325) * (293.15 / (273.15 + temp_c))


def peek_corona_onset_kv_m(
    radius_m: float = CONDUCTOR_RADIUS_M,
    roughness_m0: float = CONDUCTOR_ROUGHNESS_M0,
    temp_c: float = AIR_TEMP_C,
    pressure_kpa: float = AIR_PRESSURE_KPA,
) -> float:
    """Corona inception electric field (kV/m RMS) per Peek's formula."""
    delta = air_density_factor(temp_c, pressure_kpa)
    r_cm = max(radius_m * 100.0, 0.05)
    e_peak_kv_m = AIR_BREAKDOWN_STP_KV_M * roughness_m0 * delta * (
        1.0 + 0.301 / math.sqrt(delta * r_cm)
    )
    return e_peak_kv_m / math.sqrt(2.0)


def breakdown_strength_kv_m(
    temp_c: float = AIR_TEMP_C,
    pressure_kpa: float = AIR_PRESSURE_KPA,
    rel_humidity: float = AIR_REL_HUMIDITY,
) -> float:
    """Effective air breakdown strength (kV/m RMS) corrected for air density & humidity."""
    delta = air_density_factor(temp_c, pressure_kpa)
    # High humidity (>70%) + mist/dust slightly reduces breakdown strength in non-uniform gaps
    humidity_factor = 1.0 - 0.12 * max(0.0, rel_humidity - 0.50)
    return (AIR_BREAKDOWN_STP_KV_M * delta * humidity_factor) / math.sqrt(2.0)


def flashover_probability(
    gap_m: float,
    v_rms_v: float = V_PHASE_RMS_V,
    e_local_rms_kv_m: float = 0.0,
    temp_c: float = AIR_TEMP_C,
    pressure_kpa: float = AIR_PRESSURE_KPA,
    rel_humidity: float = AIR_REL_HUMIDITY,
) -> float:
    """Air-gap breakdown flashover probability (0..1) per Weibull / IEC 60071 curve.

    Combines short-gap (rod-plane/conductor) conditions and local electric-field thresholds.
    """
    if gap_m <= 0.008:
        return 1.0
    delta = air_density_factor(temp_c, pressure_kpa)
    hum_k = 1.0 - 0.15 * max(0.0, rel_humidity - 0.50)
    # 50% withstand voltage (U50 peak, kV) for rod-plane gap (distance in meters):
    # U50 ~ 500 * d^0.6 (Paris) for large gaps; small gaps (<0.3 m) approximated linearly ~1100*d kV/m
    # with switching overvoltage margin factor k_ov = 2.2
    u50_rms_v = min(1100e3 * gap_m, 500e3 * (gap_m ** 0.6)) * delta * hum_k / math.sqrt(2.0)
    v_eff = v_rms_v * 1.15  # 24 kV grid overvoltage fluctuation margin
    # Standard deviation sigma = 8% (IEC 60071)
    sigma = max(0.08 * u50_rms_v, 500.0)
    z_gap = (v_eff - u50_rms_v) / sigma
    p_gap = 0.5 * (1.0 + math.erf(z_gap / math.sqrt(2.0)))

    e_bd = breakdown_strength_kv_m(temp_c, pressure_kpa, rel_humidity)
    z_e = (e_local_rms_kv_m - e_bd) / (0.10 * e_bd)
    p_e = 0.5 * (1.0 + math.erf(z_e / math.sqrt(2.0)))
    return float(np.clip(max(p_gap, p_e), 0.0, 1.0))


def _phase_voltage_phasors(v_phase_rms: float = V_PHASE_RMS_V) -> np.ndarray:
    """Complex RMS phase voltage vector [V_A, V_B, V_C] (V)."""
    return np.array(
        [v_phase_rms * complex(math.cos(a), math.sin(a)) for a in PHASE_ANGLES_RAD],
        dtype=np.complex128,
    )


class MaxwellLineChargeSolver:
    """3-phase infinite line-charge solver via Maxwell potential coefficient matrix P (with z=0 ground image)."""

    def __init__(
        self,
        conductor_yz: Optional[Dict[str, Tuple[float, float]]] = None,
        radius_m: float = CONDUCTOR_RADIUS_M,
        v_phase_rms: float = V_PHASE_RMS_V,
    ) -> None:
        self.conductor_yz = conductor_yz or CONDUCTOR_YZ
        self.radius_m = radius_m
        self.v_phase_rms = v_phase_rms
        self.coords = np.array([self.conductor_yz[ph] for ph in PHASE_NAMES], dtype=np.float64)
        self.potential_matrix = self._build_potential_matrix()
        self.voltages = _phase_voltage_phasors(v_phase_rms)
        self.line_charges = np.linalg.solve(self.potential_matrix, self.voltages)  # C/m RMS

    def _build_potential_matrix(self) -> np.ndarray:
        n = len(PHASE_NAMES)
        p_mat = np.zeros((n, n), dtype=np.float64)
        coef = 1.0 / (2.0 * math.pi * EPS0)
        for i in range(n):
            yi, zi = self.coords[i]
            for j in range(n):
                yj, zj = self.coords[j]
                if i == j:
                    p_mat[i, j] = coef * math.log((2.0 * zi) / self.radius_m)
                else:
                    d_ij = math.hypot(yi - yj, zi - zj)
                    d_img = math.hypot(yi - yj, zi + zj)
                    p_mat[i, j] = coef * math.log(d_img / d_ij)
        return p_mat

    def potential_phasor(self, points: np.ndarray) -> np.ndarray:
        """Complex electric potential V (V RMS) at point array [N, 3]."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        y = pts[:, 1:2]
        z = pts[:, 2:3]
        coef = 1.0 / (2.0 * math.pi * EPS0)
        dy = y - self.coords[:, 0][None, :]
        dz = z - self.coords[:, 1][None, :]
        dz_img = z + self.coords[:, 1][None, :]
        r = np.maximum(np.hypot(dy, dz), self.radius_m)
        r_img = np.hypot(dy, dz_img)
        return coef * (np.log(r_img / r) @ self.line_charges)

    def field_phasor(self, points: np.ndarray) -> np.ndarray:
        """Complex electric field [Ex, Ey, Ez] (V/m RMS) at point array [N, 3]."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        y = pts[:, 1:2]
        z = pts[:, 2:3]
        coef = 1.0 / (2.0 * math.pi * EPS0)
        dy = y - self.coords[:, 0][None, :]
        dz = z - self.coords[:, 1][None, :]
        dz_img = z + self.coords[:, 1][None, :]
        r2 = np.maximum(dy * dy + dz * dz, self.radius_m ** 2)
        r2_img = dy * dy + dz_img * dz_img
        gy = coef * (dy / r2 - dy / r2_img)
        gz = coef * (dz / r2 - dz_img / r2_img)
        e = np.zeros((pts.shape[0], 3), dtype=np.complex128)
        e[:, 1] = gy @ self.line_charges
        e[:, 2] = gz @ self.line_charges
        return e


class CSM3DElectricFieldSolver:
    """3D CSM field solver: 3 Maxwell phase lines + grounded induced charges on pole & 2 crossarms.

    Satisfies boundary condition V = 0 on the BTLT spun-concrete pole surface (z in [5.5, 10.2] m) and 2 steel crossarms,
    while maintaining 22 kV (12.7 kV phase RMS) on the 3 main conductors.
    """

    def __init__(
        self,
        v_phase_rms: float = V_PHASE_RMS_V,
        include_grounded_structure: bool = True,
        regularization: float = 1e-18,
    ) -> None:
        self.v_phase_rms = v_phase_rms
        self.include_grounded_structure = include_grounded_structure
        self.base_lines = MaxwellLineChargeSolver(v_phase_rms=v_phase_rms)
        self.point_charges_pos = np.zeros((0, 3), dtype=np.float64)
        self.point_charges_q = np.zeros((0,), dtype=np.complex128)
        self.line_charges = self.base_lines.line_charges.copy()
        self.boundary_rms_error_v = 0.0
        if include_grounded_structure:
            self._solve_csm(regularization=regularization)

    @staticmethod
    def _build_grounded_csm_nodes() -> Tuple[np.ndarray, np.ndarray]:
        """Generate pairs of (fictitious charge INSIDE conductor, boundary point on conductor SURFACE)."""
        q_pos = []
        b_pos = []
        # 1. BTLT pole body (z from 6.0 to 10.1 m) - charges on pole axis, boundary points on pole shell
        for z in np.linspace(6.0, POLE_HEIGHT_M - 0.1, 14):
            frac = z / POLE_HEIGHT_M
            r = POLE_R_BASE_M * (1.0 - frac) + POLE_R_TOP_M * frac
            q_pos.append([0.0, 0.0, z])
            for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                b_pos.append([r * math.cos(ang), r * math.sin(ang), z])

        # 2. Main crossarm (x = MAIN_XARM_X, z = MAIN_XARM_Z, y in [-1.18, 1.18])
        for y in np.linspace(-0.48 * MAIN_XARM_LEN_Y, 0.48 * MAIN_XARM_LEN_Y, 15):
            if abs(y) < 0.08:
                continue
            q_pos.append([MAIN_XARM_X, y, MAIN_XARM_Z])
            b_pos.append([MAIN_XARM_X + 0.04, y, MAIN_XARM_Z])
            b_pos.append([MAIN_XARM_X, y, MAIN_XARM_Z + 0.04])

        # 3. FCO crossarm (x = FCO_XARM_X, z = FCO_XARM_Z, y in [-1.05, 1.05])
        for y in np.linspace(-0.48 * FCO_XARM_LEN_Y, 0.48 * FCO_XARM_LEN_Y, 13):
            if abs(y) < 0.08:
                continue
            q_pos.append([FCO_XARM_X, y, FCO_XARM_Z])
            b_pos.append([FCO_XARM_X + 0.04, y, FCO_XARM_Z])
            b_pos.append([FCO_XARM_X, y, FCO_XARM_Z + 0.04])

        return np.array(q_pos, dtype=np.float64), np.array(b_pos, dtype=np.float64)

    @staticmethod
    def _point_potential_matrix(eval_pts: np.ndarray, q_pts: np.ndarray, min_r: float = 0.02) -> np.ndarray:
        coef = 1.0 / (4.0 * math.pi * EPS0)
        diff = eval_pts[:, None, :] - q_pts[None, :, :]
        r = np.maximum(np.linalg.norm(diff, axis=-1), min_r)
        q_img = q_pts.copy()
        q_img[:, 2] *= -1.0
        r_img = np.linalg.norm(eval_pts[:, None, :] - q_img[None, :, :], axis=-1)
        return coef * (1.0 / r - 1.0 / r_img)

    def _solve_csm(self, regularization: float = 1e-18) -> None:
        q_pos, b_gnd = self._build_grounded_csm_nodes()
        # Boundary points on the 3 phase conductors (at x = 0, ±1.5, ±3.0 m) to hold exact 22 kV near pole
        b_cond = []
        v_cond = []
        v_ph = _phase_voltage_phasors(self.v_phase_rms)
        for i, ph in enumerate(PHASE_NAMES):
            yc, zc = CONDUCTOR_YZ[ph]
            for x in (-3.0, -1.5, 0.0, 1.5, 3.0):
                b_cond.append([x, yc + CONDUCTOR_RADIUS_M, zc])
                v_cond.append(v_ph[i])
        b_cond_arr = np.array(b_cond, dtype=np.float64)

        b_all = np.vstack([b_gnd, b_cond_arr])
        v_rhs = np.concatenate(
            [np.zeros(len(b_gnd), dtype=np.complex128), np.array(v_cond, dtype=np.complex128)]
        )
        # Columns 0..2: 3 infinite phase lines; columns 3..: grounded point charges
        n_b = len(b_all)
        n_q = len(q_pos)
        a_lines = np.zeros((n_b, 3), dtype=np.float64)
        coef_l = 1.0 / (2.0 * math.pi * EPS0)
        for j in range(3):
            yj, zj = self.base_lines.coords[j]
            dy = b_all[:, 1] - yj
            dz = b_all[:, 2] - zj
            dz_img = b_all[:, 2] + zj
            r = np.maximum(np.hypot(dy, dz), CONDUCTOR_RADIUS_M)
            r_img = np.hypot(dy, dz_img)
            a_lines[:, j] = coef_l * np.log(r_img / r)

        a_pts = self._point_potential_matrix(b_all, q_pos, min_r=0.025)
        a_mat = np.hstack([a_lines, a_pts])

        # Column normalization for numerical conditioning (light Tikhonov regularization on point charges)
        col_scale = np.maximum(np.linalg.norm(a_mat, axis=0), 1.0)
        a_scaled = a_mat / col_scale[None, :]
        # Complex least-squares solve (add light penalty)
        reg_diag = np.full(3 + n_q, math.sqrt(max(regularization, 1e-4)), dtype=np.float64)
        reg_diag[:3] = 1e-6  # do not penalize the 3 main phase line charges
        a_aug = np.vstack([a_scaled, np.diag(reg_diag)])
        v_aug = np.concatenate([v_rhs, np.zeros(3 + n_q, dtype=np.complex128)])
        # Higher weight for phase-conductor boundary conditions
        w = np.ones(len(v_aug), dtype=np.float64)
        w[len(b_gnd) : n_b] = 4.0
        sol_scaled, _, _, _ = np.linalg.lstsq(a_aug * w[:, None], v_aug * w, rcond=None)
        sol = sol_scaled / col_scale

        self.line_charges = sol[:3]
        self.point_charges_pos = q_pos
        self.point_charges_q = sol[3:]
        resid = a_mat @ sol - v_rhs
        self.boundary_rms_error_v = float(np.sqrt(np.mean(np.abs(resid) ** 2)))

    def potential_phasor(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        coef_l = 1.0 / (2.0 * math.pi * EPS0)
        dy = pts[:, 1:2] - self.base_lines.coords[:, 0][None, :]
        dz = pts[:, 2:3] - self.base_lines.coords[:, 1][None, :]
        dz_img = pts[:, 2:3] + self.base_lines.coords[:, 1][None, :]
        r = np.maximum(np.hypot(dy, dz), CONDUCTOR_RADIUS_M)
        r_img = np.hypot(dy, dz_img)
        v = coef_l * (np.log(r_img / r) @ self.line_charges)
        if len(self.point_charges_q) > 0:
            v = v + self._point_potential_matrix(pts, self.point_charges_pos, min_r=0.04) @ self.point_charges_q
        return v

    def field_phasor_v_m(self, points: np.ndarray) -> np.ndarray:
        """Complex electric field [Ex, Ey, Ez] (V/m RMS) at point array [N, 3]."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        n = pts.shape[0]
        coef_l = 1.0 / (2.0 * math.pi * EPS0)
        dy = pts[:, 1:2] - self.base_lines.coords[:, 0][None, :]
        dz = pts[:, 2:3] - self.base_lines.coords[:, 1][None, :]
        dz_img = pts[:, 2:3] + self.base_lines.coords[:, 1][None, :]
        r2 = np.maximum(dy * dy + dz * dz, CONDUCTOR_RADIUS_M ** 2)
        r2_img = dy * dy + dz_img * dz_img
        e = np.zeros((n, 3), dtype=np.complex128)
        e[:, 1] = coef_l * ((dy / r2 - dy / r2_img) @ self.line_charges)
        e[:, 2] = coef_l * ((dz / r2 - dz_img / r2_img) @ self.line_charges)

        if len(self.point_charges_q) > 0:
            coef_p = 1.0 / (4.0 * math.pi * EPS0)
            q_pts = self.point_charges_pos
            q_img = q_pts.copy()
            q_img[:, 2] *= -1.0
            # Process in chunks to avoid high RAM usage for large N
            chunk = 4096
            for s in range(0, n, chunk):
                p_sub = pts[s : s + chunk]
                d1 = p_sub[:, None, :] - q_pts[None, :, :]
                r1 = np.maximum(np.linalg.norm(d1, axis=-1, keepdims=True), 0.05)
                d2 = p_sub[:, None, :] - q_img[None, :, :]
                r2p = np.linalg.norm(d2, axis=-1, keepdims=True)
                g = coef_p * (d1 / (r1 ** 3) - d2 / (r2p ** 3))
                e[s : s + chunk] += np.tensordot(g, self.point_charges_q, axes=([1], [0]))
        return e

    def field_rms_kv_m(self, points: np.ndarray) -> np.ndarray:
        """Elliptical RMS electric field magnitude E_rms = sqrt(|Ex|^2 + |Ey|^2 + |Ez|^2) (kV/m)."""
        e = self.field_phasor_v_m(points)
        return np.sqrt(np.sum(np.abs(e) ** 2, axis=-1)) * 1e-3

    def field_instantaneous_kv_m(self, points: np.ndarray, t_s: float) -> np.ndarray:
        """Instantaneous electric field vector E(x, y, z, t) (kV/m) at time t_s."""
        e = self.field_phasor_v_m(points)
        rot = math.sqrt(2.0) * complex(math.cos(GRID_OMEGA * t_s), math.sin(GRID_OMEGA * t_s))
        return np.real(e * rot) * 1e-3

    def build_field_map(
        self,
        grid_min: Tuple[float, float, float] = FIELD_GRID_MIN,
        grid_max: Tuple[float, float, float] = FIELD_GRID_MAX,
        shape: Tuple[int, int, int] = FIELD_GRID_SHAPE,
    ) -> "FieldMap3D":
        xs = np.linspace(grid_min[0], grid_max[0], shape[0])
        ys = np.linspace(grid_min[1], grid_max[1], shape[1])
        zs = np.linspace(grid_min[2], grid_max[2], shape[2])
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
        e_rms = self.field_rms_kv_m(pts).reshape(shape).astype(np.float32)
        v_rms = (np.abs(self.potential_phasor(pts)) * 1e-3).reshape(shape).astype(np.float32)
        return FieldMap3D(
            grid_min=np.array(grid_min, dtype=np.float64),
            grid_max=np.array(grid_max, dtype=np.float64),
            e_rms_kv_m=e_rms,
            v_rms_kv=v_rms,
            source="csm_3d_22kv",
        )


@dataclass
class FieldMap3D:
    """Precomputed 3D electric field map (CSM or Elmer FEM), supporting CPU & GPU interpolation."""

    grid_min: np.ndarray       # [3]
    grid_max: np.ndarray       # [3]
    e_rms_kv_m: np.ndarray     # [Nx, Ny, Nz] float32
    v_rms_kv: np.ndarray       # [Nx, Ny, Nz] float32
    source: str = "unknown"

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            grid_min=self.grid_min,
            grid_max=self.grid_max,
            e_rms_kv_m=self.e_rms_kv_m,
            v_rms_kv=self.v_rms_kv,
            source=np.array(self.source),
        )

    @classmethod
    def load(cls, path: str) -> "FieldMap3D":
        d = np.load(path, allow_pickle=False)
        return cls(
            grid_min=d["grid_min"].astype(np.float64),
            grid_max=d["grid_max"].astype(np.float64),
            e_rms_kv_m=d["e_rms_kv_m"].astype(np.float32),
            v_rms_kv=d["v_rms_kv"].astype(np.float32),
            source=str(d["source"]),
        )

    def _trilinear(self, grid: np.ndarray, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        nx, ny, nz = grid.shape
        span = self.grid_max - self.grid_min
        u = np.clip((pts - self.grid_min) / span, 0.0, 1.0)
        gx = u[:, 0] * (nx - 1)
        gy = u[:, 1] * (ny - 1)
        gz = u[:, 2] * (nz - 1)

        i0 = np.clip(np.floor(gx).astype(np.int64), 0, nx - 2)
        j0 = np.clip(np.floor(gy).astype(np.int64), 0, ny - 2)
        k0 = np.clip(np.floor(gz).astype(np.int64), 0, nz - 2)
        tx = gx - i0
        ty = gy - j0
        tz = gz - k0

        c000 = grid[i0, j0, k0]
        c100 = grid[i0 + 1, j0, k0]
        c010 = grid[i0, j0 + 1, k0]
        c110 = grid[i0 + 1, j0 + 1, k0]
        c001 = grid[i0, j0, k0 + 1]
        c101 = grid[i0 + 1, j0, k0 + 1]
        c011 = grid[i0, j0 + 1, k0 + 1]
        c111 = grid[i0 + 1, j0 + 1, k0 + 1]

        c00 = c000 * (1.0 - tx) + c100 * tx
        c10 = c010 * (1.0 - tx) + c110 * tx
        c01 = c001 * (1.0 - tx) + c101 * tx
        c11 = c011 * (1.0 - tx) + c111 * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        return c0 * (1.0 - tz) + c1 * tz

    def query_e_rms(self, points: np.ndarray) -> np.ndarray:
        """Trilinearly interpolate E_rms (kV/m) at point array [N, 3] (or [3])."""
        single = np.asarray(points).ndim == 1
        vals = self._trilinear(self.e_rms_kv_m, points)
        return vals[0] if single else vals

    def query_v_rms(self, points: np.ndarray) -> np.ndarray:
        single = np.asarray(points).ndim == 1
        vals = self._trilinear(self.v_rms_kv, points)
        return vals[0] if single else vals

    def query_e_grad(self, point: np.ndarray, eps: float = 0.03) -> np.ndarray:
        """Central-difference gradient grad(E_rms) (kV/m^2) at a single point [3]."""
        p = np.asarray(point, dtype=np.float64)
        probes = np.array(
            [
                p + [eps, 0.0, 0.0],
                p - [eps, 0.0, 0.0],
                p + [0.0, eps, 0.0],
                p - [0.0, eps, 0.0],
                p + [0.0, 0.0, eps],
                p - [0.0, 0.0, eps],
            ],
            dtype=np.float64,
        )
        vals = self._trilinear(self.e_rms_kv_m, probes)
        return np.array(
            [vals[0] - vals[1], vals[2] - vals[3], vals[4] - vals[5]], dtype=np.float64
        ) / (2.0 * eps)

    def to_torch(self, device: str = "cuda"):
        """Convert field map to a PyTorch GPU tensor for thousands of parallel envs in Isaac Lab."""
        return TorchFieldMap3D(self, device=device)


class TorchFieldMap3D:
    """GPU trilinear interpolation using `torch.nn.functional.grid_sample`."""

    def __init__(self, fmap: FieldMap3D, device: str = "cuda") -> None:
        import torch

        self.device = device
        # 5D grid_sample expects [N, C, D, H, W] corresponding to axes (z, y, x)
        vol = np.transpose(fmap.e_rms_kv_m, (2, 1, 0))[None, None, :, :, :].copy()
        self.vol = torch.from_numpy(vol).to(device=device, dtype=torch.float32)
        self.grid_min = torch.tensor(fmap.grid_min, device=device, dtype=torch.float32)
        self.grid_span = torch.tensor(fmap.grid_max - fmap.grid_min, device=device, dtype=torch.float32)

    def query_e_rms(self, points):
        """points: Tensor [B, 3] -> Tensor [B] (kV/m RMS)."""
        import torch.nn.functional as F

        norm = 2.0 * ((points - self.grid_min) / self.grid_span) - 1.0
        norm = norm.clamp(-1.0, 1.0)
        grid = norm.view(1, -1, 1, 1, 3)
        out = F.grid_sample(self.vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out.view(-1)
