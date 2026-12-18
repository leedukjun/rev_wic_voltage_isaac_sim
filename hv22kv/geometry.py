"""3D distance computation and minimum approach distance (MAD) checks for a 22 kV pole."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from hv22kv.constants import (
    CONDUCTOR_RADIUS_M,
    CONDUCTOR_SPAN_HALF_X,
    CONDUCTOR_YZ,
    FCO_C_RING_CLOSED,
    FCO_HINGE_X,
    FCO_HINGE_Z,
    FCO_PHASE_Y,
    FCO_TUBE_RADIUS_M,
    FCO_XARM_LEN_Y,
    FCO_XARM_SECTION,
    FCO_XARM_X,
    FCO_XARM_Z,
    MAD_QCVN_22KV_M,
    MAIN_XARM_LEN_Y,
    MAIN_XARM_SECTION,
    MAIN_XARM_X,
    MAIN_XARM_Z,
    PHASE_NAMES,
    POLE_HEIGHT_M,
    POLE_R_BASE_M,
    POLE_R_TOP_M,
    fco_ring_pos,
)


@dataclass(frozen=True)
class CapsuleObstacle:
    """Capsule obstacle (line segment p0-p1, radius r)."""

    name: str
    kind: str  # "phase" | "ground" | "fco_live"
    phase: Optional[str]
    p0: np.ndarray
    p1: np.ndarray
    radius: float


@dataclass
class ClearanceReport:
    min_phase_dist_m: Dict[str, float]
    min_ground_dist_m: float
    min_other_phase_dist_m: float
    min_any_phase_dist_m: float
    closest_hazard_name: str
    closest_hazard_dist_m: float
    closest_hazard_normal: np.ndarray  # unit vector pointing AWAY from obstacle
    wrist_mad_violated: bool


def point_to_segment_dist_and_normal(
    point: np.ndarray, p0: np.ndarray, p1: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return (distance, closest_point, normal_from_obstacle_to_point)."""
    px, py, pz = float(point[0]), float(point[1]), float(point[2])
    ax, ay, az = float(p0[0]), float(p0[1]), float(p0[2])
    abx, aby, abz = float(p1[0]) - ax, float(p1[1]) - ay, float(p1[2]) - az
    ab_sq = abx * abx + aby * aby + abz * abz
    if ab_sq < 1e-12:
        cx, cy, cz = ax, ay, az
    else:
        t = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / ab_sq
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        cx, cy, cz = ax + t * abx, ay + t * aby, az + t * abz
    dx, dy, dz = px - cx, py - cy, pz - cz
    dist = (dx * dx + dy * dy + dz * dz) ** 0.5
    if dist < 1e-9:
        normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        inv = 1.0 / dist
        normal = np.array([dx * inv, dy * inv, dz * inv], dtype=np.float64)
    return dist, np.array([cx, cy, cz], dtype=np.float64), normal


def point_to_pole_surface(point: np.ndarray) -> Tuple[float, np.ndarray]:
    """Distance from a point to the tapered BTLT spun-concrete pole surface (z in [0, POLE_HEIGHT_M])."""
    z_c = float(np.clip(point[2], 0.0, POLE_HEIGHT_M))
    frac = z_c / POLE_HEIGHT_M
    r_pole = POLE_R_BASE_M * (1.0 - frac) + POLE_R_TOP_M * frac
    radial = np.array([point[0], point[1], 0.0], dtype=np.float64)
    r_dist = float(np.linalg.norm(radial))
    dz = point[2] - z_c
    dr = max(0.0, r_dist - r_pole)
    dist = float(np.hypot(dr, dz))
    if r_dist < r_pole and 0.0 <= point[2] <= POLE_HEIGHT_M:
        dist = r_dist - r_pole
    if r_dist > 1e-9:
        n_xy = radial / r_dist
    else:
        n_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    normal = np.array([n_xy[0] * (dr if dist > 0 else 1.0), n_xy[1] * (dr if dist > 0 else 1.0), dz])
    n_norm = float(np.linalg.norm(normal))
    normal = normal / n_norm if n_norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    return dist, normal


def build_pole_obstacles(fco_c_angle_rad: float | None = None) -> List[CapsuleObstacle]:
    """Build list of energized and grounded obstacles on the 22 kV pole."""
    obs: List[CapsuleObstacle] = []
    for ph in PHASE_NAMES:
        y, z = CONDUCTOR_YZ[ph]
        obs.append(
            CapsuleObstacle(
                name=f"phase_{ph}",
                kind="phase",
                phase=ph,
                p0=np.array([-CONDUCTOR_SPAN_HALF_X, y, z], dtype=np.float64),
                p1=np.array([CONDUCTOR_SPAN_HALF_X, y, z], dtype=np.float64),
                radius=CONDUCTOR_RADIUS_M,
            )
        )
        # Jumper lead from main conductor down to FCO top contact (energized)
        ring_top = np.array(fco_ring_pos(ph, 0.2617993878), dtype=np.float64)  # 15 deg
        obs.append(
            CapsuleObstacle(
                name=f"fco_jumper_{ph}",
                kind="fco_live",
                phase=ph,
                p0=np.array([MAIN_XARM_X + 0.10, y, z], dtype=np.float64),
                p1=ring_top,
                radius=0.006,
            )
        )
        # Energized FCO upper terminal (stationary upper contact)
        obs.append(
            CapsuleObstacle(
                name=f"fco_top_{ph}",
                kind="fco_live",
                phase=ph,
                p0=ring_top - np.array([0.05, 0.0, 0.0]),
                p1=ring_top,
                radius=0.025,
            )
        )

    # Main crossarm & FCO crossarm (grounded steel)
    obs.append(
        CapsuleObstacle(
            name="main_crossarm",
            kind="ground",
            phase=None,
            p0=np.array([MAIN_XARM_X, -0.5 * MAIN_XARM_LEN_Y, MAIN_XARM_Z], dtype=np.float64),
            p1=np.array([MAIN_XARM_X, 0.5 * MAIN_XARM_LEN_Y, MAIN_XARM_Z], dtype=np.float64),
            radius=0.5 * MAIN_XARM_SECTION * 1.2,
        )
    )
    obs.append(
        CapsuleObstacle(
            name="fco_crossarm",
            kind="ground",
            phase=None,
            p0=np.array([FCO_XARM_X, -0.5 * FCO_XARM_LEN_Y, FCO_XARM_Z], dtype=np.float64),
            p1=np.array([FCO_XARM_X, 0.5 * FCO_XARM_LEN_Y, FCO_XARM_Z], dtype=np.float64),
            radius=0.5 * FCO_XARM_SECTION * 1.2,
        )
    )
    return obs


def evaluate_clearances(
    metallic_points: Iterable[np.ndarray],
    target_phase: str = "C",
    obstacles: Optional[List[CapsuleObstacle]] = None,
    mad_m: float = MAD_QCVN_22KV_M,
) -> ClearanceReport:
    """Evaluate minimum distances from all metallic UR10e points to phases & ground."""
    if obstacles is None:
        obstacles = build_pole_obstacles()

    min_phase = {ph: float("inf") for ph in PHASE_NAMES}
    min_ground = float("inf")
    closest_name = "none"
    closest_dist = float("inf")
    closest_normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for pt in metallic_points:
        p = np.asarray(pt, dtype=np.float64)
        # BTLT spun-concrete pole (grounded / damp concrete)
        d_pole, n_pole = point_to_pole_surface(p)
        if d_pole < min_ground:
            min_ground = d_pole
        if d_pole < closest_dist:
            closest_dist = d_pole
            closest_name = "pole_body"
            closest_normal = n_pole

        for ob in obstacles:
            d_raw, _, normal = point_to_segment_dist_and_normal(p, ob.p0, ob.p1)
            d = d_raw - ob.radius
            if ob.kind in ("phase", "fco_live") and ob.phase is not None:
                if d < min_phase[ob.phase]:
                    min_phase[ob.phase] = d
            elif ob.kind == "ground":
                if d < min_ground:
                    min_ground = d
            if d < closest_dist:
                closest_dist = d
                closest_name = ob.name
                closest_normal = normal

    other_phases = [min_phase[ph] for ph in PHASE_NAMES if ph != target_phase]
    min_other = min(other_phases) if other_phases else float("inf")
    min_any = min(min_phase.values())
    # MAD violated when any metallic joint comes within < 0.70 m of an energized phase or ground (while working near phases)
    violated = (min_any < mad_m) or (min_ground < mad_m)

    return ClearanceReport(
        min_phase_dist_m=min_phase,
        min_ground_dist_m=min_ground,
        min_other_phase_dist_m=min_other,
        min_any_phase_dist_m=min_any,
        closest_hazard_name=closest_name,
        closest_hazard_dist_m=closest_dist,
        closest_hazard_normal=closest_normal,
        wrist_mad_violated=violated,
    )


def segment_segment_dist_and_normal(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> Tuple[float, np.ndarray]:
    """Return (min Euclidean distance, unit normal pointing FROM segment B TOWARD segment A)."""
    ax0, ay0, az0 = float(a0[0]), float(a0[1]), float(a0[2])
    bx0, by0, bz0 = float(b0[0]), float(b0[1]), float(b0[2])
    ux, uy, uz = float(a1[0]) - ax0, float(a1[1]) - ay0, float(a1[2]) - az0
    vx, vy, vz = float(b1[0]) - bx0, float(b1[1]) - by0, float(b1[2]) - bz0
    wx, wy, wz = ax0 - bx0, ay0 - by0, az0 - bz0
    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    denom = a * c - b * b
    if denom < 1e-10:
        sn, sd, tn, td = 0.0, 1.0, e, c
    else:
        sn, sd, tn, td = b * e - c * d, denom, a * e - b * d, denom
        if sn < 0.0:
            sn, tn, td = 0.0, e, c
        elif sn > sd:
            sn, tn, td = sd, e + b, c
    if tn < 0.0:
        tn = 0.0
        if -d < 0.0:
            sn = 0.0
        elif -d > a:
            sn = sd
        else:
            sn, sd = -d, a
    elif tn > td:
        tn = td
        if (-d + b) < 0.0:
            sn = 0.0
        elif (-d + b) > a:
            sn = sd
        else:
            sn, sd = (-d + b), a
    sc = 0.0 if abs(sn) < 1e-10 else sn / sd
    tc = 0.0 if (abs(tn) < 1e-10 or abs(td) < 1e-12) else tn / td
    dx = wx + sc * ux - tc * vx
    dy = wy + sc * uy - tc * vy
    dz = wz + sc * uz - tc * vz
    dist = (dx * dx + dy * dy + dz * dz) ** 0.5
    if dist < 1e-9:
        return 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    inv = 1.0 / dist
    return dist, np.array([dx * inv, dy * inv, dz * inv], dtype=np.float64)


def segment_to_pole_surface(a0: np.ndarray, a1: np.ndarray) -> Tuple[float, np.ndarray]:
    """Approximate minimum distance from segment [a0, a1] to the tapered BTLT pole surface."""
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p1 = np.array([0.0, 0.0, POLE_HEIGHT_M], dtype=np.float64)
    # Closest point on the tapered pole lies near the closest point on the pole axis; check endpoints + axis-closest.
    ax0, ay0, az0 = float(a0[0]), float(a0[1]), float(a0[2])
    ux, uy, uz = float(a1[0]) - ax0, float(a1[1]) - ay0, float(a1[2]) - az0
    denom = ux * ux + uy * uy
    t_xy = float(np.clip(-(ax0 * ux + ay0 * uy) / denom, 0.0, 1.0)) if denom > 1e-10 else 0.0
    best_d = float("inf")
    best_n = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for t in (0.0, 0.5, 1.0, t_xy):
        pt = np.array([ax0 + t * ux, ay0 + t * uy, az0 + t * uz], dtype=np.float64)
        d, n = point_to_pole_surface(pt)
        if d < best_d:
            best_d, best_n = d, n
    return best_d, best_n


def evaluate_capsule_clearances(
    metallic_capsules: Iterable[Tuple[str, np.ndarray, np.ndarray, float]],
    target_phase: str = "C",
    obstacles: Optional[List[CapsuleObstacle]] = None,
    mad_m: float = MAD_QCVN_22KV_M,
) -> ClearanceReport:
    """Evaluate minimum outer-shell surface distances from UR10e metallic capsules to phases & ground."""
    if obstacles is None:
        obstacles = build_pole_obstacles()

    min_phase = {ph: float("inf") for ph in PHASE_NAMES}
    min_ground = float("inf")
    closest_name = "none"
    closest_dist = float("inf")
    closest_normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for cap_name, p0, p1, r_cap in metallic_capsules:
        d_pole_raw, n_pole = segment_to_pole_surface(p0, p1)
        d_pole = d_pole_raw - r_cap
        if d_pole < min_ground:
            min_ground = d_pole
        if d_pole < closest_dist:
            closest_dist = d_pole
            closest_name = f"{cap_name}->pole_body"
            closest_normal = n_pole

        for ob in obstacles:
            d_raw, normal = segment_segment_dist_and_normal(p0, p1, ob.p0, ob.p1)
            d = d_raw - (ob.radius + r_cap)
            if ob.kind in ("phase", "fco_live") and ob.phase is not None:
                if d < min_phase[ob.phase]:
                    min_phase[ob.phase] = d
            elif ob.kind == "ground":
                if d < min_ground:
                    min_ground = d
            if d < closest_dist:
                closest_dist = d
                closest_name = f"{cap_name}->{ob.name}"
                closest_normal = normal

    other_phases = [min_phase[ph] for ph in PHASE_NAMES if ph != target_phase]
    min_other = min(other_phases) if other_phases else float("inf")
    min_any = min(min_phase.values())
    violated = (min_any < mad_m) or (min_ground < mad_m)

    return ClearanceReport(
        min_phase_dist_m=min_phase,
        min_ground_dist_m=min_ground,
        min_other_phase_dist_m=min_other,
        min_any_phase_dist_m=min_any,
        closest_hazard_name=closest_name,
        closest_hazard_dist_m=closest_dist,
        closest_hazard_normal=closest_normal,
        wrist_mad_violated=violated,
    )


def tip_phase_distances(
    tip_pos: np.ndarray, obstacles: Optional[List[CapsuleObstacle]] = None
) -> Tuple[Dict[str, float], float]:
    """Distances from hot-stick tip (tool_tip) to each phase and to ground."""
    if obstacles is None:
        obstacles = build_pole_obstacles()
    p = np.asarray(tip_pos, dtype=np.float64)
    d_phase = {ph: float("inf") for ph in PHASE_NAMES}
    d_ground, _ = point_to_pole_surface(p)
    for ob in obstacles:
        d_raw, _, _ = point_to_segment_dist_and_normal(p, ob.p0, ob.p1)
        d = d_raw - ob.radius
        if ob.kind in ("phase", "fco_live") and ob.phase is not None:
            d_phase[ob.phase] = min(d_phase[ob.phase], d)
        elif ob.kind == "ground":
            d_ground = min(d_ground, d)
    return d_phase, d_ground


def fco_c_tip_to_ring_dist(tip_pos: np.ndarray, angle_rad: float) -> float:
    ring = np.array(fco_ring_pos("C", angle_rad), dtype=np.float64)
    return float(np.linalg.norm(np.asarray(tip_pos, dtype=np.float64) - ring))


def _unused_check() -> Tuple[float, float]:
    # Keep FCO_C_RING_CLOSED / FCO_TUBE_RADIUS_M import references for external scripts
    return FCO_C_RING_CLOSED[0], FCO_TUBE_RADIUS_M
