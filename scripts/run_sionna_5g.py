#!/usr/bin/env python3
"""Calibrate 5G NR SNR-to-BLER lookup table using NVIDIA Sionna (or LDPC fallback)."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.constants import DATA_DIR
from hv22kv.network.sionna_bridge import generate_sionna_bler_lut


def main() -> None:
    out = os.path.join(DATA_DIR, "sionna_5g_lut.npz")
    path, backend = generate_sionna_bler_lut(out)
    print(f"[Sionna/5G] Generated {path} using backend={backend}")


if __name__ == "__main__":
    main()
