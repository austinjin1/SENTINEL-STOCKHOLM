#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_17b**, pre-review (rulings part 3, P3-1). It is addendum_17a
(no code change) plus the outputs of the A1 rebuild, pinned (review item A7; lead rulings A1-A1d):
- the inputs design `$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl` and its report, built under addendum_17;
- the re-derived G3 counts, split and power file, built under addendum_17a.
Fits run under this entry after the lead re-stamps G4, and each refuses a design not built from the codes file in force.

    python -B scripts/eval/bioassess_r3_register_codepin_17b.py table
    python -B scripts/eval/bioassess_r3_register_codepin_17b.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_17a",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_17a.py"))
_R17A = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_17a"] = _R17A
_spec.loader.exec_module(_R17A)
R = _R17A.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_17b.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_17a.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a17b.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_17a.md",
                               "docs/preregistration/bioassess_f_split.json", "docs/preregistration/power_f_v1.json")
R.DATA = R.DATA + ("$RUNS/bioassess/round3/g3/g3_counts.json", "$RUNS/bioassess/f_track/fdev_r3/design_inputs.pkl",
                   "$RUNS/bioassess/f_track/fdev_r3/design_inputs.json")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_17b.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_17b")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
