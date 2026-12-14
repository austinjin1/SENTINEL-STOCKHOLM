#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the M5-F round-3 code-pin entry **addendum_20**, pre-review (rulings part 3, P3-1): the confirmatory
comparators are the published methods only (lead rulings of 2026-12-09 on the user's decision, rows cd0b3e328877 and
da4d6bb7c3a4). It builds on addendum_19 (stamped `6adc1f766f95`); addendum_19a is withdrawn.

    python -B scripts/eval/bioassess_r3_register_codepin_20.py table
    python -B scripts/eval/bioassess_r3_register_codepin_20.py register [--dry-run]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("bioassess_r3_register_codepin_19",
                                               Path(__file__).with_name("bioassess_r3_register_codepin_19.py"))
_R19 = importlib.util.module_from_spec(_spec)
sys.modules["bioassess_r3_register_codepin_19"] = _R19
_spec.loader.exec_module(_R19)
R = _R19.R

R.ENTRIES = R.ENTRIES + ("scripts/eval/bioassess_r3_register_codepin_20.py",)
R.EXTRA_CODE = R.EXTRA_CODE + ("scripts/eval/bioassess_r3_register_codepin_19.py",
                               "scripts/eval/bioassess_r3_postg4_cpu_20.sh", "scripts/eval/bioassess_r3_member_units_20.sh",
                               "scripts/eval/bioassess_r3_memlm_units_20.sh")
R.TESTS = R.TESTS + ("tests/test_bioassess_r3_a20.py",)
R.GOVERNANCE = R.GOVERNANCE + ("docs/preregistration/bioassess_round3_addendum_19.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_published_only_20261209.md",
                               "docs/preregistration/bioassess_round3_lead_ruling_published_only_a_20261209.md")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "register"])
    ap.add_argument("--entry", default="docs/preregistration/bioassess_round3_addendum_20.md")
    ap.add_argument("--model", default="bioassess_round3_addendum_20")
    ap.add_argument("--not-pinned", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.exit({"table": R.cmd_table, "register": R.cmd_register}[args.cmd](args))
