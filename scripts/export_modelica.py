#!/usr/bin/env python3
"""Export OpenModelica model HV22kVFeeder.mo and build_fmu.mos."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hv22kv.electrical.openmodelica_export import export_modelica_project


def main() -> None:
    mo, mos = export_modelica_project()
    print(f"[Modelica] Exported {mo} and {mos}")


if __name__ == "__main__":
    main()
