#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_23**, pre-review (rulings part 3, P3-1): the French
freeze-candidate writer, and the look's refusal of a label on a cell the candidate marks label-ineligible (lead
ruling of 2026-12-15 on the F-Z nitrate-N interaction, row 9cf322dbc3da). It builds on addendum_22.

    python -B scripts/eval/bioassess_r3_register_codepin_23.py table
    python -B scripts/eval/bioassess_r3_register_codepin_23.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_22",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_22.py"))
_P = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_22"] = _P
_spec.loader.exec_module(_P)
R = _P.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_23.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_22.py",
                               "scripts/eval/bioassess_f_freeze_candidate.py")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a23.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_22.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_fz_no3n_interaction_20261215.md",
                               "docs/preregistration/bioassess_round3_addendum_13.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_23.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_23")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
