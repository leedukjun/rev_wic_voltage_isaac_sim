#!/usr/bin/env python3
"""Normalize downloaded Poly Haven .usdc models to Z-up, meters, XY-centered, grounded at z = 0.

Requires OpenUSD Python bindings (`pxr`, bundled with Isaac Sim / Isaac Lab `.venv`).
Generates `<asset_id>_aligned.usda` wrappers plus `assets/cc0_models/manifest.json` so
`scripts/generate_assets.py` can instantiate real 3D trees and street props with exact scaling.
Exits cleanly (code 0) if `pxr` is unavailable on the local machine.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import site
import sys
from typing import Any, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import ASSETS_CC0_DIR


def _ensure_pxr(allow_sim_app: bool = True) -> Tuple[bool, Any]:
    """Import OpenUSD `pxr`, searching Isaac Sim's bundled extscache and falling back to SimulationApp."""
    try:
        from pxr import Usd, UsdGeom  # noqa: F401
        return True, None
    except Exception:
        pass

    roots = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    roots.append(sys.prefix)
    for base in dict.fromkeys(r for r in roots if r and os.path.isdir(r)):
        for pat in (
            os.path.join(base, "isaacsim", "extscache", "omni.usd.libs*", "pxr", "__init__.py"),
            os.path.join(base, "isaacsim", "kit", "extscore", "omni.usd.libs*", "pxr", "__init__.py"),
            os.path.join(base, "omni.usd.libs*", "pxr", "__init__.py"),
        ):
            for init_py in glob.glob(pat):
                pkg_parent = os.path.dirname(os.path.dirname(init_py))
                if pkg_parent not in sys.path:
                    sys.path.insert(0, pkg_parent)
                try:
                    from pxr import Usd, UsdGeom  # noqa: F401
                    return True, None
                except Exception:
                    pass

    if allow_sim_app:
        try:
            os.environ.setdefault("ACCEPT_EULA", "Y")
            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            os.environ.setdefault("PRIVACY_CONSENT", "Y")
            from isaacsim import SimulationApp

            print("[CC0] Booting headless SimulationApp briefly to load pxr...", flush=True)
            sim_app = SimulationApp({"headless": True})
            from pxr import Usd, UsdGeom  # noqa: F401
            return True, sim_app
        except Exception as exc:
            print(f"[CC0] SimulationApp pxr bootstrap unavailable ({exc}); skipping.", flush=True)

    return False, None


def _align_model(asset_id: str, model_dir: str, usd_name: str) -> dict | None:
    from pxr import Usd, UsdGeom

    usd_path = os.path.join(model_dir, usd_name)
    if not os.path.isfile(usd_path):
        return None
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        return None

    up_axis = UsdGeom.GetStageUpAxis(stage) or "Y"
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    top_children = [c for c in stage.GetPseudoRoot().GetChildren() if c.IsValid()]
    def_prim = stage.GetDefaultPrim()
    prim_ref_suffix = ""
    if def_prim and def_prim.IsValid():
        root = def_prim
    else:
        if not top_children:
            return None
        root = top_children[0]
        prim_ref_suffix = f"<{root.GetPath()}>"
    if len(top_children) > 1:
        names = [c.GetName() for c in top_children]
        print(f"[CC0] Note: {asset_id} has multiple top-level prims {names}; referencing {root.GetPath()}", flush=True)

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    rng = bbox_cache.ComputeWorldBound(root).ComputeAlignedBox()
    if rng.IsEmpty():
        return None

    lo = rng.GetMin()
    hi = rng.GetMax()
    corners = [
        (lo[0] * mpu, lo[1] * mpu, lo[2] * mpu),
        (hi[0] * mpu, lo[1] * mpu, lo[2] * mpu),
        (lo[0] * mpu, hi[1] * mpu, lo[2] * mpu),
        (hi[0] * mpu, hi[1] * mpu, lo[2] * mpu),
        (lo[0] * mpu, lo[1] * mpu, hi[2] * mpu),
        (hi[0] * mpu, lo[1] * mpu, hi[2] * mpu),
        (lo[0] * mpu, hi[1] * mpu, hi[2] * mpu),
        (hi[0] * mpu, hi[1] * mpu, hi[2] * mpu),
    ]
    if str(up_axis).upper() == "Y":
        # Rx(+90 deg): (x, y, z) -> (x, -z, y) converts Y-up to Z-up
        corners = [(x, -z, y) for x, y, z in corners]
        rx_deg = 90.0
    else:
        rx_deg = 0.0

    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    zs = [c[2] for c in corners]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    sx, sy, sz = xmax - xmin, ymax - ymin, zmax - zmin
    if sz < 1e-4:
        return None

    aligned_name = f"{asset_id}_aligned.usda"
    aligned_path = os.path.join(ASSETS_CC0_DIR, aligned_name)
    content = f"""#usda 1.0
(
    defaultPrim = "Asset"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "Asset"
{{
    def Xform "Model" (
        prepend references = @./{asset_id}/{usd_name}@{prim_ref_suffix}
    )
    {{
        double3 xformOp:translate = ({-cx:.4f}, {-cy:.4f}, {-zmin:.4f})
        float3 xformOp:rotateXYZ = ({rx_deg:.1f}, 0.0, 0.0)
        float3 xformOp:scale = ({mpu:.5f}, {mpu:.5f}, {mpu:.5f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
    }}
}}
"""
    with open(aligned_path, "w", encoding="utf-8") as f:
        f.write(content)
    return {
        "aligned": aligned_name,
        "up_axis": str(up_axis),
        "mpu": round(mpu, 5),
        "size_xyz": [round(sx, 3), round(sy, 3), round(sz, 3)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize downloaded Poly Haven .usdc models to Z-up, meters, z=0.")
    parser.add_argument("--no-sim-app", action="store_true", help="Do not launch Isaac Sim SimulationApp if pxr is missing.")
    args = parser.parse_args()

    if not os.path.isdir(ASSETS_CC0_DIR):
        print("[CC0] No assets/cc0_models directory; skipping alignment.")
        return
    has_pxr, sim_app = _ensure_pxr(allow_sim_app=not args.no_sim_app)
    if not has_pxr:
        print("[CC0] pxr (OpenUSD) not installed in this Python env; skipping CC0 model alignment.")
        return

    try:
        manifest = {}
        for entry in sorted(os.listdir(ASSETS_CC0_DIR)):
            mdir = os.path.join(ASSETS_CC0_DIR, entry)
            stamp = os.path.join(mdir, ".ok")
            if not (os.path.isdir(mdir) and os.path.isfile(stamp)):
                continue
            with open(stamp, encoding="utf-8") as sf:
                usd_name = sf.read().strip()
            try:
                info = _align_model(entry, mdir, usd_name)
                if info:
                    manifest[entry] = info
                    print(f"[CC0] Aligned {entry}: up={info['up_axis']} size={info['size_xyz']} m -> {info['aligned']}", flush=True)
            except Exception as exc:
                print(f"[Warn] Failed to align {entry}: {exc}", flush=True)

        manifest_path = os.path.join(ASSETS_CC0_DIR, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[CC0] Saved {manifest_path} ({len(manifest)} models ready)", flush=True)
    finally:
        if sim_app is not None:
            sim_app.close()


if __name__ == "__main__":
    main()
