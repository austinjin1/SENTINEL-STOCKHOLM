#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_21a**, pre-review (rulings part 3, P3-1): the one-line fix that
makes the `look-comparators` stage run (addendum_21 loaded `bioassess_f_final.py` without registering it in
`sys.modules`), with the end-to-end test addendum_21 lacked. It builds on addendum_21 (row b029f2f5a9e2, stamped
f311133c6ed9).

    python -B scripts/eval/bioassess_r3_register_codepin_21a.py table
    python -B scripts/eval/bioassess_r3_register_codepin_21a.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_21",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_21.py"))
_R21 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_21"] = _R21
_spec.loader.exec_module(_R21)
R = _R21.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_21a.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_21.py",)
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a21a.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_21.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_c7_d4_tie_20261215.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_21a.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_21a")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
