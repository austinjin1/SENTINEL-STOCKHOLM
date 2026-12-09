#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_17a**, pre-review (rulings part 3, P3-1). It is addendum_17
(row 7c08f19bb8c2) with no code change. It leaves out of the pin the three files the A1 rebuild rewrites, so that the
rebuild's G3, split and power steps can run in turn under one pin:
- `round3/g3/g3_counts.json` (pinned since addendum_14);
- `docs/preregistration/bioassess_f_split.json` and `power_f_v1.json` (pinned since addendum_15).
Addendum_17b pins them again, with the rebuilt inputs design, once the rebuild has run. New files only: registrar,
launcher, test, entry document.

    python -B scripts/eval/bioassess_r3_register_codepin_17a.py table
    python -B scripts/eval/bioassess_r3_register_codepin_17a.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_17",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_17.py"))
_R17 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_17"] = _R17
_spec.loader.exec_module(_R17)
R = _R17.R

REBUILT = ("$RUNS/bioassess/round3/g3/g3_counts.json", "docs/preregistration/bioassess_f_split.json",
           "docs/preregistration/power_f_v1.json")
R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_17a.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_17.py",
                               "scripts/eval/bioassess_r3_rebuild_17a.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a17a.py",)
R.GOVERNANCE = tuple(g for g in R.GOVERNANCE if g not in REBUILT) + (
    "docs/preregistration/bioassess_round3_addendum_17.md",)
R.DATA = tuple(d for d in R.DATA if d not in REBUILT)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_17a.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_17a")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
